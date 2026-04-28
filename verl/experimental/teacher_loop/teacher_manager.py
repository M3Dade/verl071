# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
from typing import Any, Optional
from uuid import uuid4

import ray
import torch
from omegaconf import DictConfig
from tensordict import TensorDict
from torch.nn import functional as F

from verl.experimental.agent_loop import AsyncLLMServerManager
from verl.protocol import DataProto
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.tokenizer import normalize_token_ids
from verl.workers.config import DistillationConfig, DistillationLossConfig


def _get_teacher_sampling_params(
    distillation_config: DistillationConfig,
    distillation_loss_config: DistillationLossConfig,
) -> dict[str, Any]:
    """Get sampling parameters for teacher model when computing log probabilities for distillation."""
    if distillation_config.teacher_model.inference.temperature != 1.0:
        raise NotImplementedError("vLLM does not support temperature for prompt_logprobs.")

    num_logprobs = distillation_loss_config.topk if distillation_loss_config.loss_settings.use_topk else 0
    return {
        "max_tokens": 1,
        "temperature": distillation_config.teacher_model.inference.temperature,
        "prompt_logprobs": num_logprobs,
    }


def _pad_teacher_outputs(
    teacher_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    prompt_width: int,
    response_width: int,
    prompt_length: int,
    response_length: int,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO(wuxibin): remove padding and use tensordict.
    left_pad_size = prompt_width - prompt_length
    right_pad_size = response_width - response_length
    padding = (0, 0, left_pad_size, right_pad_size)
    return (
        F.pad(teacher_ids, padding, value=pad_token_id).unsqueeze(0),
        F.pad(teacher_logprobs, padding, value=0.0).unsqueeze(0),
    )


def _unpad_teacher_inputs(data: DataProto) -> tuple[list[int], int, int]:
    """Unpad valid sequence ids and prompt/response lengths from a single sample.
    The sample is a left-padded prompt concatenated with a right-padded response.
    TODO(wuxibin): remove padding and use tensordict.
    """
    assert len(data) == 1, "Teacher logprob computation expects a single sample"

    input_ids = data.batch["input_ids"][0]
    attention_mask = data.batch["attention_mask"][0]
    prompt_width = data.batch["prompts"][0].shape[0]
    response_width = data.batch["responses"][0].shape[0]
    assert attention_mask.shape[0] == prompt_width + response_width, (
        "attention_mask sequence length must match prompt and response widths"
    )
    valid_prompt_length = int(attention_mask[:prompt_width].sum().item())
    valid_response_length = int(attention_mask[-response_width:].sum().item())
    prompt_num_padding = prompt_width - valid_prompt_length
    sequence_ids = input_ids[prompt_num_padding : prompt_width + valid_response_length]
    sequence_ids = normalize_token_ids(sequence_ids)
    return sequence_ids, valid_prompt_length, valid_response_length


class AsyncTeacherLLMServerManager(AsyncLLMServerManager):
    """Teacher-specific async client used for distillation logprob computation."""

    def __init__(
        self,
        config: DictConfig,
        servers: list[tuple[str, ray.actor.ActorHandle]],
        load_balancer_handle: ray.actor.ActorHandle,
        distillation_config: DictConfig | DistillationConfig,
        pad_token_id: int,
    ):
        super().__init__(config=config, servers=servers, load_balancer_handle=load_balancer_handle)
        if isinstance(distillation_config, DistillationConfig):
            self.distillation_config = distillation_config
        else:
            self.distillation_config: DistillationConfig = omega_conf_to_dataclass(distillation_config)
        self.distillation_loss_config: DistillationLossConfig = self.distillation_config.distillation_loss
        self.pad_token_id = pad_token_id

    async def compute_teacher_logprobs_single(
        self,
        sequence_ids: list[int],
        multi_modal_data: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute teacher log probabilities for a single unpadded sequence."""
        multi_modal_data = multi_modal_data or {}
        teacher_output = await self.generate(
            request_id=uuid4().hex,
            prompt_ids=sequence_ids,
            sampling_params=_get_teacher_sampling_params(self.distillation_config, self.distillation_loss_config),
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
        )
        # Shapes: # S, (1 or K), where S is the response length, K is either 1 or topk depending on
        # the distillation loss settings.
        teacher_ids = torch.tensor(teacher_output.extra_fields["prompt_ids"], dtype=torch.int32)
        teacher_logprobs = torch.tensor(teacher_output.extra_fields["prompt_logprobs"])
        assert teacher_ids.shape[0] == teacher_logprobs.shape[0] == len(sequence_ids)
        return teacher_ids, teacher_logprobs

    async def compute_teacher_logprobs_batch(self, data: DataProto) -> DataProto:
        """Compute teacher log probabilities for a batch of prompt-response pairs.

        For standard distillation (OPD/K1), the teacher sees the same prompt as the student:
            context = [student_prompt_tokens, response_tokens]

        For RLSD (RL with Self-Distillation, arXiv:2604.03128), the teacher is privileged:
            context = [student_prompt_tokens, answer_suffix_tokens, response_tokens]
        This gives Δ_t = log P_T(y_t|x,r,y<t) - log P_S(y_t|x,y<t) per token.

        RLSD mode is activated automatically when "teacher_prompt" is present in
        data.non_tensor_batch (added by prepare_mmfinereason.py). The answer suffix
        ``\\n\\nThe answer is: {ground_truth}`` is tokenised and spliced between the
        student prompt tokens and the response tokens before sending to vLLM.
        After receiving teacher logprobs for the extended sequence, the answer-suffix
        positions are discarded and only the original prompt + response positions are
        retained, so the output shape is unchanged.
        """
        multi_modal_data_batch = data.non_tensor_batch.get("teacher_multi_modal_data")

        # RLSD: if teacher_prompt column is present, activate privileged-teacher mode.
        use_rlsd_teacher = "teacher_prompt" in data.non_tensor_batch
        reward_model_gt = None
        if use_rlsd_teacher:
            reward_model = data.non_tensor_batch.get("reward_model")
            # reward_model is np.ndarray of dicts (shape=(batch,)); check the first element.
            if reward_model is not None and isinstance(reward_model[0], dict) and "ground_truth" in reward_model[0]:
                reward_model_gt = [d["ground_truth"] for d in reward_model]
            else:
                use_rlsd_teacher = False  # ground_truth unavailable; fall back
        # ====== 🚀 我们加的防崩溃补丁 开始 ======
        if not hasattr(self, 'tokenizer'):
            import logging
            from transformers import AutoTokenizer
            logging.info("⚠️ [HotFix] AsyncTeacherLLMServerManager missing tokenizer. Loading dynamically...")
            # 直接硬编码你的 Qwen3-VL 路径，最稳妥，绝不出错
            self.tokenizer = AutoTokenizer.from_pretrained(
                "/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct", 
                trust_remote_code=True
            )
        # ====== 🚀 我们加的防崩溃补丁 结束 ======

        # Text-only tokenizer (handles both processor and plain tokenizer objects).
        text_tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)

        tasks = []
        lengths = []            # (prompt_length, response_length) per sample
        answer_suffix_lens = []  # how many answer-suffix tokens were inserted (0 for non-RLSD)
        prompt_width = data.batch["prompts"].shape[1]
        response_width = data.batch["responses"].shape[1]

        # Compute logprobs for each sample in the batch
        for i in range(len(data)):
            item = data[i : i + 1]
            sequence_ids, prompt_length, response_length = _unpad_teacher_inputs(item)
            multi_modal_data = None if multi_modal_data_batch is None else multi_modal_data_batch[i]

            answer_suffix_len = 0
            if use_rlsd_teacher and reward_model_gt is not None:
                # Build teacher context: student_prompt + answer_suffix + response.
                # Only the answer suffix is tokenised here; the image tokens that are
                # already embedded in student_prompt are reused unchanged.
                answer = str(reward_model_gt[i])
                answer_suffix = f"\n\nThe answer is: {answer}"
                answer_ids = text_tokenizer.encode(answer_suffix, add_special_tokens=False)
                answer_tensor = torch.tensor(answer_ids, dtype=torch.int32)
                # Splice: [prompt_ids] + [answer_ids] + [response_ids]
                # sequence_ids is list[int] from normalize_token_ids; convert to tensor for cat.
                prompt_tensor = torch.tensor(sequence_ids[:prompt_length], dtype=torch.int32)
                response_tensor = torch.tensor(sequence_ids[prompt_length:], dtype=torch.int32)

                # Guard: if the student's response contains visual special token IDs
                # (e.g. hallucinated <|image_pad|> 151655), splicing them into the
                # teacher sequence would cause vLLM's masked_scatter assertion to fire
                # (totalElements > srcSize).  Replacing them with an arbitrary "safe" ID
                # corrupts delta_t because log P_T and log P_S would be for different
                # tokens.  The correct action is to skip the RLSD splice for this sample
                # and fall back to standard teacher (no privileged answer).  delta_t then
                # reflects model drift rather than privileged-info gain for this one
                # sample, which is acceptable and identical to what the frozen-teacher
                # baseline already does.
                _VISUAL_IDS = {151652, 151653, 151654, 151655, 151656}
                _response_ids_set = set(response_tensor.tolist())
                if _response_ids_set & _VISUAL_IDS:
                    _bad = sorted(_response_ids_set & _VISUAL_IDS)
                    print(
                        f"[TeacherManager] sample {i}: response contains visual token IDs "
                        f"{_bad} — skipping RLSD splice to avoid vLLM masked_scatter crash."
                    )
                    # answer_suffix_len stays 0; sequence_ids stays as the original list.
                else:
                    sequence_ids = torch.cat([prompt_tensor, answer_tensor, response_tensor])
                    answer_suffix_len = len(answer_ids)

            lengths.append((prompt_length, response_length))
            answer_suffix_lens.append(answer_suffix_len)
            tasks.append(
                asyncio.create_task(
                    self.compute_teacher_logprobs_single(
                        sequence_ids=sequence_ids,
                        multi_modal_data=multi_modal_data,
                    )
                )
            )
        outputs = await asyncio.gather(*tasks)

        # Pad the teacher logprobs and ids
        padded_teacher_ids = []
        padded_teacher_logprobs = []
        for (teacher_ids, teacher_logprobs), (prompt_length, response_length), answer_suffix_len in zip(
            outputs, lengths, answer_suffix_lens, strict=True
        ):
            if answer_suffix_len > 0:
                # teacher_ids / teacher_logprobs have shape:
                #   (prompt_length + answer_suffix_len + response_length, K)
                # We discard the answer-suffix positions so the shape matches
                # (prompt_length + response_length, K), then pad as usual.
                teacher_ids = torch.cat(
                    [teacher_ids[:prompt_length], teacher_ids[-response_length:]]
                )
                teacher_logprobs = torch.cat(
                    [teacher_logprobs[:prompt_length], teacher_logprobs[-response_length:]]
                )

            padded_ids, padded_logprobs = _pad_teacher_outputs(
                teacher_ids,
                teacher_logprobs,
                prompt_width=prompt_width,
                response_width=response_width,
                prompt_length=prompt_length,
                response_length=response_length,
                pad_token_id=self.pad_token_id,
            )
            padded_teacher_ids.append(padded_ids)
            padded_teacher_logprobs.append(padded_logprobs)

        batch = TensorDict(
            {
                "teacher_ids": torch.cat(padded_teacher_ids),
                "teacher_logprobs": torch.cat(padded_teacher_logprobs),
            },
            batch_size=len(data),
        )
        return DataProto(batch=batch)
