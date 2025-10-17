import os
from abc import ABC, abstractmethod
from typing import Literal

from PIL import Image
import torch
import warnings
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoProcessor, LlavaForConditionalGeneration, \
	AutoModelForCausalLM, GenerationConfig, \
	AutoModel, AutoTokenizer

# Retro-compatibility with DocOwl2 (DocOwl2 needs transformers 4.38.2 but some new modules are not found there)
from importlib.metadata import version, PackageNotFoundError
from packaging import version as pkg_version

try:
	other_version = version("transformers")  # e.g., transformers
	if pkg_version.parse(other_version) >= pkg_version.parse("4.55.0"):
		from transformers import Llama4ForConditionalGeneration, Gemma3ForConditionalGeneration, LlavaNextForConditionalGeneration, Qwen2_5_VLForConditionalGeneration, PaliGemmaForConditionalGeneration, Qwen2VLForConditionalGeneration, MllamaForConditionalGeneration
except PackageNotFoundError:
	# otherpackage not installed
	pass


class GenericVLM(ABC):
	SUPPORTED_MODELS = {}
	def __init__(self, base_model: str, model=None, processor=None, tokenizer=None, max_new_tokens=50, img_dir: str = "",
				 show_warnings: Literal['never', 'once', 'allways'] = 'once', local_files_only:bool=False):
		self.model_name = base_model
		self.model = model
		self.img_dir = img_dir
		self.tokenizer = tokenizer
		self.processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True, local_files_only=local_files_only) if processor is None else processor
		self.show_warnings = show_warnings
		self.max_new_tokens = max_new_tokens
		self.warnings_shown = {}

	def simple_generate(self, text: str, image_path: str):
		return self.generate([("user", text, image_path)])

	def generate(self, conversation: list[(str, str, str)]):
		"""
		@param conversation: [(role, text, img_path), (role, text, img_path), ...] img_path can be None
		@return:
		"""
		input_texts, generated_texts = self.batch_generate([conversation])
		return input_texts[0], generated_texts[0]

	@abstractmethod
	def batch_generate(self, conversations: list[list[(str, str, str)]]):
		"""
		@param conversations:  [[(role, text, img_path), (role, text, img_path), ...], [...]] img_path can be None
		@return:
		"""
		pass

	@staticmethod
	def image_paths(conversations: list[list[(str, str, str)]], apply_func=None):
		"""
		@param conversations:
		@param apply_func: lambda function to apply to every path (for example append an absolute path)
		@return:
		"""
		if apply_func is None:
			apply_func = lambda a: a
		return [[apply_func(image_path) for _, _, image_path in conversation if image_path is not None] for conversation
				in conversations]

	def show_warning(self, text: str, warn_type: str):
		if warn_type not in self.warnings_shown:
			self.warnings_shown[warn_type] = 0
		if self.show_warnings == 'allways' or (self.show_warnings == 'once' and self.warnings_shown[warn_type] == 0):
			self.warnings_shown[warn_type] += 1
			warnings.warn(text)

class LlavaModel(GenericVLM):
	DEFAULT_MODEL = "llava-hf/llava-1.5-7b-hf"
	SUPPORTED_MODELS = {"llava-hf/llava-1.5-7b-hf", "llava-hf/llava-1.5-13b-hf"}

	def __init__(self, base_model: str = DEFAULT_MODEL, max_new_tokens: int = 50, model=None, processor=None, tokenizer=None,
				 img_dir: str = "", precision = torch.float16, show_warnings: Literal['never', 'once', 'allways'] = 'once',
				 local_files_only:bool=False):
		self.precision = precision
		model = LlavaForConditionalGeneration.from_pretrained(base_model, torch_dtype=self.precision, device_map="auto", local_files_only=local_files_only) if model is None else model
		#processor = AutoProcessor.from_pretrained(base_model) if processor is None else processor
		super().__init__(base_model=base_model, model=model, processor=processor, tokenizer=tokenizer, max_new_tokens=max_new_tokens, img_dir=img_dir, show_warnings=show_warnings)

	@staticmethod
	def format_conversation_step(text: str, role: str = "user", img: str = None):
		# https://huggingface.co/docs/transformers/en/model_doc/llava#single-image-inference
		conversation_step = {
			"role": role,
			"content": []
		}
		if img is not None:
			conversation_step["content"].append({"type": "image", "image": img})
		conversation_step["content"].append({"type": "text", "text": text})
		return conversation_step

	def batch_generate(self, conversations: list[list[(str, str, str)]]):
		"""
		WARNING!! HF batch inference on LlaVa models doesn't work properly (I don't know why tho) Use batches of 1 until fixed
		@param conversations:  [[(role, text, img_path), (role, text, img_path), ...], [...]] img_path can be None
		@return:
		"""
		if len(conversations) > 1:
			self.show_warning("WARNING!! HuggingFace batch inference on LlaVa models doesn't work properly. Generations might (will) be wrong", "llava_batch_not_supported")

		formatted_conversations = [[self.format_conversation_step(role=role, text=text, img=img) for role, text, img in conversation] for conversation in conversations]
		images = self.image_paths(conversations, lambda a: Image.open(os.path.join(self.img_dir, a)).convert("RGB"))
		# Get the first appearing image per conversation as LLava only supports 1 image per conversation
		images = [conver_imgs[0] for conver_imgs in images]

		prompts = [self.processor.apply_chat_template(conversation, add_generation_prompt=True) for conversation in formatted_conversations]
		inputs = self.processor(images=images, text=prompts, padding=True, return_tensors="pt").to(self.model.device, self.precision)
		output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)

		input_tokens = output[:, :inputs['input_ids'].size(1)]
		generated_tokens = output[:, inputs['input_ids'].size(1):]
		input_texts = self.processor.batch_decode(input_tokens, skip_special_tokens=True)
		generated_texts = self.processor.batch_decode(generated_tokens, skip_special_tokens=True)
		return input_texts, generated_texts

class LlavaNextModel(LlavaModel):
	DEFAULT_MODEL = "llava-hf/llava-v1.6-mistral-7b-hf"
	SUPPORTED_MODELS = {
		"llava-hf/llava-v1.6-mistral-7b-hf",
		"llava-hf/llava-v1.6-vicuna-7b-hf",
		"llava-hf/llava-v1.6-vicuna-13b-hf",
		"llava-hf/llava-v1.6-34b-hf",
		"llava-hf/llama3-llava-next-8b-hf",
		"llava-hf/llava-next-72b-hf",
		"llava-hf/llava-next-110b-hf"}

	def __init__(self, base_model: str = DEFAULT_MODEL, max_new_tokens: int = 50, model=None, processor=None,
				 img_dir: str = "", precision = torch.float16, show_warnings: Literal['never', 'once', 'allways'] = 'once',
				 local_files_only:bool=False):
		model = LlavaNextForConditionalGeneration.from_pretrained(base_model, torch_dtype=precision,
																  device_map="auto",
																  low_cpu_mem_usage=True,
																  local_files_only=local_files_only) if model is None else model
		#processor = LlavaNextProcessor.from_pretrained(base_model, padding_side="left") if processor is None else processor
		super().__init__(base_model=base_model, max_new_tokens=max_new_tokens, model=model, processor=processor,
						 img_dir=img_dir, show_warnings=show_warnings, precision=precision)

class PaliGemmaModel(GenericVLM):
	DEFAULT_MODEL = "google/paligemma-3b-mix-224"
	SUPPORTED_MODELS = {
		"google/paligemma-3b-mix-224": {"precision": torch.float32},
		"google/paligemma-3b-mix-448": {"precision": torch.float32},
		"google/paligemma-3b-mix-896": {"precision": torch.float32},
		"google/paligemma2-3b-pt-224": {"precision": torch.bfloat16},
		"google/paligemma2-3b-pt-448": {"precision": torch.bfloat16},
		"google/paligemma2-3b-pt-896": {"precision": torch.bfloat16},
		"google/paligemma2-10b-pt-224": {"precision": torch.bfloat16},
		"google/paligemma2-10b-pt-448": {"precision": torch.bfloat16},
		"google/paligemma2-10b-pt-896": {"precision": torch.bfloat16},
		"google/paligemma2-28b-pt-224": {"precision": torch.bfloat16},
		"google/paligemma2-28b-pt-448": {"precision": torch.bfloat16},
		"google/paligemma2-28b-pt-896": {"precision": torch.bfloat16},
		"google/paligemma2-3b-ft-docci-448": {"precision": torch.bfloat16},
		"google/paligemma2-10b-ft-docci-448": {"precision": torch.bfloat16},
	}

	def __init__(self, base_model: str = DEFAULT_MODEL, max_new_tokens: int = 50, processor=None,
				 img_dir: str = "", show_warnings: Literal['never', 'once', 'allways'] = 'once', local_files_only:bool=False):
		self.precision = self.SUPPORTED_MODELS[base_model]["precision"]
		model = PaliGemmaForConditionalGeneration.from_pretrained(base_model, torch_dtype=self.precision, device_map="auto", local_files_only=local_files_only).eval()
		super().__init__(base_model=base_model, model=model, processor=processor, max_new_tokens=max_new_tokens,
						 img_dir=img_dir, show_warnings=show_warnings)

	@staticmethod
	def build_task_prompt(text: str | list = None, lang: str = "en", task: Literal['cap', 'caption', 'describe', 'ocr', 'answer', 'question', 'detect', 'segment'] = 'answer'):
		# https://ai.google.dev/gemma/docs/paligemma/prompt-system-instructions
		match task:
			case 'cap':
				return f"cap {lang}\n"
			case 'caption':
				return f"caption {lang}\n"
			case 'describe':
				return f"describe {lang}\n"
			case 'ocr':
				return f"ocr"
			case 'answer':
				return f"answer {lang} {text}\n"
			case 'question':
				return f"question {lang} {text}\n"
			case 'detect':
				return f"detect {text.join(' ; ')}\n"
			case 'segment':
				return f"segment {text}\n"

	def simple_generate(self, text: str, image_path: str, lang: str = "en", task: Literal['cap', 'caption', 'describe', 'ocr', 'answer', 'question', 'detect', 'segment'] = 'answer'):
		image = Image.open(os.path.join(self.img_dir, image_path)).convert("RGB")

		# Instruct the model to create a caption in English
		prompt = self.build_task_prompt(text, lang, task)
		model_inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(torch.bfloat16).to(self.model.device)
		input_len = model_inputs["input_ids"].shape[-1]

		with torch.inference_mode():
			output = self.model.generate(**model_inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
			input_tokens = output[0][:input_len]
			generated_tokens = output[0][input_len:]
			input_text = self.processor.decode(input_tokens, skip_special_tokens=True)
			generated_text = self.processor.decode(generated_tokens, skip_special_tokens=True)
			return input_text, generated_text

	def generate(self, conversation: list[(str, str, str)], lang: str = "en", task: Literal['cap', 'caption', 'describe', 'ocr', 'answer', 'question', 'detect', 'segment'] = 'answer'):
		if len(conversation) > 1:
			self.show_warning("WARNING! PaliGemma doesn't support conversational input, we will use only the first step of the conversation for this inference.", "paligemma_conversation")
			conversation = [conversation[0]]
		input_texts, generated_texts = self.batch_generate(conversation, lang=lang, task=task)
		return input_texts[0], generated_texts[0]

	@staticmethod
	def format_conversation_step(text: str, role: str = "user", img: str = None):
		# I got this form a warning while processing a prompt without <image> and <bos>
		return f"{'<image>' if img is not None else ''}{text}<bos>"

	def batch_generate(self, conversations: list[list[(str, str, str)]], lang: str = "en", task: Literal['cap', 'caption', 'describe', 'ocr', 'answer', 'question', 'detect', 'segment'] = 'answer'):
		if len(conversations) > 1:
			self.show_warning("WARNING!! HuggingFace batch inference on PaliGemma models doesn't work properly. Generations might (will) be wrong", "hf_batch_not_supported")

		#formatted_conversations = [[self.format_conversation_step(role=role, text=text, img=img) for role, text, img in conversation] for conversation in conversations]
		formatted_conversations = [[self.build_task_prompt(text=text, lang=lang, task=task) for _, text, _ in conversation] for conversation in conversations]
		images = self.image_paths(conversations, lambda a: Image.open(os.path.join(self.img_dir, a)).convert("RGB"))
		# Get the first appearing image per conversation as PaliGemma only supports 1 image per conversation
		images = [conver_imgs[0] for conver_imgs in images]

		prompts = []
		for conversation in formatted_conversations:
			if len(conversation) > 1:
				self.show_warning(
					"WARNING! PaliGemma doesn't support conversational input, we will use only the first step of the conversation for this inference.",
					"paligemma_conversation")
			prompts.append(conversation[0])

		inputs = self.processor(images=images, text=prompts,  padding=True, return_tensors="pt").to(self.precision).to(self.model.device)
		with torch.inference_mode():
			output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
			input_tokens = output[:, :inputs['input_ids'].size(1)]
			generated_tokens = output[:, inputs['input_ids'].size(1):]
			input_texts = self.processor.batch_decode(input_tokens, skip_special_tokens=True)
			generated_texts = self.processor.batch_decode(generated_tokens, skip_special_tokens=True)
			return input_texts, generated_texts

class MolmoModel(GenericVLM):
	DEFAULT_MODEL = "allenai/Molmo-7B-O-0924"
	SUPPORTED_MODELS = {
		"allenai/MolmoE-1B-0924",
		"allenai/Molmo-7B-O-0924",
		"allenai/Molmo-7B-D-0924",
		"allenai/Molmo-72B-0924"
	}

	def __init__(self, base_model: str = DEFAULT_MODEL, max_new_tokens: int = 50, model=None, processor=None,
				 img_dir: str = "", show_warnings: Literal['never', 'once', 'allways'] = 'once',
				 local_files_only:bool=False):
		model = AutoModelForCausalLM.from_pretrained(base_model, trust_remote_code=True, torch_dtype='auto', device_map='auto', local_files_only=local_files_only) if model is None else model
		processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True, torch_dtype='auto', device_map='auto', local_files_only=local_files_only) if processor is None else processor
		super().__init__(base_model=base_model, model=model, processor=processor, max_new_tokens=max_new_tokens,
						 img_dir=img_dir, show_warnings=show_warnings)

	def simple_generate(self, text: str, image_path: str):
		images = [Image.open(os.path.join(self.img_dir, image_path)).convert("RGB")]

		inputs = self.processor.process(images=images, text=text)

		# move inputs to the correct device and make a batch of size 1
		inputs = {k: v.to(self.model.device).unsqueeze(0) for k, v in inputs.items()}

		with torch.autocast(device_type=self.model.device.type, enabled=True, dtype=torch.bfloat16):
			output = self.model.generate_from_batch(inputs, GenerationConfig(max_new_tokens=self.max_new_tokens, stop_strings="<|endoftext|>"), tokenizer=self.processor.tokenizer)

		# only get generated tokens; decode them to text
		input_tokens = output[0, :inputs['input_ids'].size(1)]
		generated_tokens = output[0, inputs['input_ids'].size(1):]
		#all_tokens = output[0, :]
		input_text = self.processor.tokenizer.decode(input_tokens, skip_special_tokens=True)
		generated_text = self.processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)

		# print the generated text
		return input_text, generated_text

	def generate(self, conversation: list[(str, str, str)]):
		if len(conversation) > 1:
			self.show_warning("WARNING! Molmo doesn't support conversational input, we will use only the first step of the conversation for this inference.", "paligemma_conversation")
		_, text, img = conversation[0]
		return self.simple_generate(text=text, image_path=img)

	def batch_generate(self, conversations: list[list[(str, str, str)]]):
		"""
		WARNING!! HF batch inference on Molmo models doesn't work properly (I don't know why tho) Use batches of 1 until fixed
		@param conversations:  [[(role, text, img_path), (role, text, img_path), ...], [...]] img_path can be None
		@return:
		"""
		if len(conversations) > 1:
			self.show_warning(
				"WARNING!! HuggingFace batch inference on Molmo models doesn't work properly. We will perform single batch inference",
				"llava_batch_not_supported")
		"""
		import torch.nn.functional as F
		formatted_conversations = [[text for _, text, _ in conversation] for conversation in conversations]
		images = self.image_paths(conversations, lambda a: Image.open(os.path.join(self.img_dir, a)).convert("RGB"))
		# Get the first appearing image per conversation as PaliGemma only supports 1 image per conversation
		images = [conver_imgs[0] for conver_imgs in images]

		prompts = []
		for conversation in formatted_conversations:
			if len(conversation) > 1:
				self.show_warning(
					"WARNING! Molmo doesn't support conversational input, we will use only the first step of the conversation for this inference.",
					"molmo_conversation")
			prompts.append(conversation[0])

		batch_inputs = {}
		for prompt, image in zip(prompts, images):
			inputs = self.processor.process(images=image, text=prompt, return_tensors="pt")
			for k, v in inputs.items():
				unsqueezed = v.to(self.model.device).unsqueeze(0)
				if k not in batch_inputs:
					batch_inputs[k] = unsqueezed
				else:
					if k == "input_ids":
						# Add padding
						max_len = max(batch_inputs[k].shape[1], unsqueezed.shape[1])
						padded_tensor1 = F.pad(batch_inputs[k], (0, max_len - batch_inputs[k].shape[1]))
						padded_tensor2 = F.pad(unsqueezed, (0, max_len - unsqueezed.shape[1]))
						batch_inputs[k] = torch.cat([padded_tensor1, padded_tensor2], dim=0)
					else:
						batch_inputs[k] = torch.cat([batch_inputs[k], unsqueezed], dim=0)

		outputs = self.model.generate_from_batch(batch_inputs,
												GenerationConfig(max_new_tokens=self.max_new_tokens, stop_strings="<|endoftext|>"),
												tokenizer=self.processor.tokenizer)

		return self.processor.tokenizer.batch_decode(outputs, skip_special_tokens=True)
		"""
		result = [self.generate(conversation) for conversation in conversations]
		return zip(*result)

class LlamaVLMModel(LlavaModel):
	DEFAULT_MODEL = "unsloth/Llama-3.2-11B-Vision-Instruct"
	SUPPORTED_MODELS = {
		"unsloth/Llama-3.2-11B-Vision-Instruct",
		"meta-llama/Llama-3.2-11B-Vision",
	}

	def __init__(self, base_model: str = DEFAULT_MODEL, max_new_tokens: int = 50, model=None, processor=None,
				 img_dir: str = "", precision=torch.bfloat16, show_warnings: Literal['never', 'once', 'allways'] = 'once',
				 local_files_only:bool=False):
		model = MllamaForConditionalGeneration.from_pretrained(base_model, torch_dtype=precision, device_map="auto", local_files_only=local_files_only) if model is None else model
		processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True, torch_dtype='auto', device_map='auto', local_files_only=local_files_only) if processor is None else processor
		super().__init__(base_model=base_model, model=model, processor=processor, max_new_tokens=max_new_tokens,
						 img_dir=img_dir, show_warnings=show_warnings, precision=precision)

class Llama4Model(LlavaModel):
	DEFAULT_MODEL = "meta-llama/Llama-4-Scout-17B-16E-Instruct"
	SUPPORTED_MODELS = {
		"meta-llama/Llama-4-Maverick-17B-128E-Instruct",
		"meta-llama/Llama-4-Scout-17B-16E-Instruct"
	}

	def __init__(self, base_model: str = DEFAULT_MODEL, max_new_tokens: int = 50, model=None, processor=None,
				 img_dir: str = "", precision=torch.bfloat16,
				 show_warnings: Literal['never', 'once', 'allways'] = 'once', local_files_only:bool=False):
		# 1. Get the token from the environment variable
		hf_token = os.getenv("HUGGING_FACE_TOKEN")
		if not hf_token:
			raise ValueError("Hugging Face token not found in environment variables!")
		self.precision = precision
		processor = AutoProcessor.from_pretrained(base_model, token=hf_token, local_files_only=local_files_only) if processor is None else processor
		model = Llama4ForConditionalGeneration.from_pretrained(base_model,
															   attn_implementation="flex_attention",
															   device_map="auto",
															   torch_dtype=precision,
															   token=hf_token, local_files_only=local_files_only) if model is None else model
		super().__init__(base_model=base_model, model=model, processor=processor, max_new_tokens=max_new_tokens,
						 img_dir=img_dir, show_warnings=show_warnings, precision=precision)

	def batch_generate(self, conversations: list[list[(str, str, str)]]):
		formatted_conversations = [
			[self.format_conversation_step(role=role, text=text, img=img) for role, text, img in conversation] for
			conversation in conversations]
		# We don't support batch inference yet
		inputs = []
		responses = []
		for conversation in formatted_conversations:
			inputs = self.processor.apply_chat_template(
				conversation,
				add_generation_prompt=True,
				tokenize=True,
				return_dict=True,
				return_tensors="pt",
			).to(self.model.device)

			outputs = self.model.generate(
				**inputs,
				max_new_tokens=self.max_new_tokens,
			)

			inputs.append(self.processor.batch_decode(outputs[:, :inputs["input_ids"].shape[-1]])[0])
			responses.append(self.processor.batch_decode(outputs[:, inputs["input_ids"].shape[-1]:])[0])
		return inputs, responses

class Gemma3Model(LlavaModel):
	DEFAULT_MODEL = "google/gemma-3-4b-it"
	SUPPORTED_MODELS = {
		"google/gemma-3-4b-it",
		"google/gemma-3-12b-it"
	}

	def __init__(self, base_model: str = DEFAULT_MODEL, max_new_tokens: int = 50, model=None, processor=None,
				 img_dir: str = "", precision=torch.bfloat16,
				 show_warnings: Literal['never', 'once', 'allways'] = 'once', local_files_only:bool=False):
		self.precision = precision
		processor = AutoProcessor.from_pretrained(base_model, local_files_only=local_files_only) if processor is None else processor

		model = Gemma3ForConditionalGeneration.from_pretrained(base_model, device_map="auto", local_files_only=local_files_only, torch_dtype=precision, attn_implementation="flash_attention_2").eval() if model is None else model
		super().__init__(base_model=base_model, model=model, processor=processor, max_new_tokens=max_new_tokens,
						 img_dir=img_dir, show_warnings=show_warnings, precision=precision)

	def batch_generate(self, conversations: list[list[(str, str, str)]]):
		formatted_conversations = [
			[self.format_conversation_step(role=role, text=text, img=img) for role, text, img in conversation] for
			conversation in conversations]
		# We don't support batch inference yet
		prompts = []
		results = []
		for conversation in formatted_conversations:
			inputs = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(self.model.device, dtype=self.precision)

			input_len = inputs["input_ids"].shape[-1]

			with torch.inference_mode():
				generation = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)

			prompts.append(self.processor.decode(generation[0][:input_len], skip_special_tokens=True))
			results.append(self.processor.decode(generation[0][input_len:], skip_special_tokens=True))
		return prompts, results

class QwenVLModel(LlavaModel):
	DEFAULT_MODEL = "Qwen/Qwen2-VL-7B-Instruct"
	SUPPORTED_MODELS = {
		"Qwen/Qwen2-VL-2B-Instruct",
		"Qwen/Qwen2-VL-7B-Instruct",
		"Qwen/Qwen2-VL-72B-Instruct",
		"Qwen/Qwen2.5-VL-3B-Instruct",
		"Qwen/Qwen2.5-VL-7B-Instruct",
		"Qwen/Qwen2.5-VL-32B-Instruct",
		"Qwen/Qwen2.5-VL-72B-Instruct",
	}

	def __init__(self, base_model: str = DEFAULT_MODEL, max_new_tokens: int = 50, model=None, processor=None,
				 img_dir: str = "", precision=torch.bfloat16, show_warnings: Literal['never', 'once', 'allways'] = 'once',
				 local_files_only:bool=False):
		if "Qwen2.5" in base_model:
			model = Qwen2_5_VLForConditionalGeneration.from_pretrained(base_model, torch_dtype="auto", device_map="auto", local_files_only=local_files_only)
		else:
			model = Qwen2VLForConditionalGeneration.from_pretrained(base_model, torch_dtype="auto", device_map="auto", local_files_only=local_files_only) if model is None else model
		processor = AutoProcessor.from_pretrained(base_model, use_fast=True, padding_side="left", local_files_only=local_files_only) if processor is None else processor
		super().__init__(base_model=base_model, model=model, processor=processor, max_new_tokens=max_new_tokens,
						 img_dir=img_dir, show_warnings=show_warnings, precision=precision)

class InternVLModel(GenericVLM):
	DEFAULT_MODEL = "OpenGVLab/InternVL3-8B"
	SUPPORTED_MODELS = {
		"OpenGVLab/InternVL3-1B",
		"OpenGVLab/InternVL3-2B",
		"OpenGVLab/InternVL3-8B",
		"OpenGVLab/InternVL3-9B",
		"OpenGVLab/InternVL3-14B",
		"OpenGVLab/InternVL3-38B",
		"OpenGVLab/InternVL3-78B",
	}

	def __init__(self, base_model: str = DEFAULT_MODEL, max_new_tokens: int = 50, model=None, processor=None,
				 img_dir: str = "", precision=torch.bfloat16,
				 show_warnings: Literal['never', 'once', 'allways'] = 'once', local_files_only:bool=False):
		self.precision = precision
		model = AutoModel.from_pretrained(base_model, torch_dtype=precision, load_in_8bit=False, low_cpu_mem_usage=True, attn_implementation="flash_attention_2",#use_flash_attn=True,
										  trust_remote_code=True, device_map="auto", local_files_only=local_files_only).eval() if model is None else model
		# For large models, to use multi_gpu, check out their page for the extra code and device_map https://huggingface.co/OpenGVLab/InternVL3-78B
		# processor = AutoProcessor.from_pretrained(base_model) if processor is None else processor
		tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, use_fast=False, local_files_only=local_files_only)
		super().__init__(base_model=base_model, model=model, processor=processor, tokenizer=tokenizer, max_new_tokens=max_new_tokens,
						 img_dir=img_dir, show_warnings=show_warnings)

	IMAGENET_MEAN = (0.485, 0.456, 0.406)
	IMAGENET_STD = (0.229, 0.224, 0.225)

	def build_transform(self, input_size):
		MEAN, STD = self.IMAGENET_MEAN, self.IMAGENET_STD
		transform = T.Compose([
			T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
			T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
			T.ToTensor(),
			T.Normalize(mean=MEAN, std=STD)
		])
		return transform

	def find_closest_aspect_ratio(self, aspect_ratio, target_ratios, width, height, image_size):
		best_ratio_diff = float('inf')
		best_ratio = (1, 1)
		area = width * height
		for ratio in target_ratios:
			target_aspect_ratio = ratio[0] / ratio[1]
			ratio_diff = abs(aspect_ratio - target_aspect_ratio)
			if ratio_diff < best_ratio_diff:
				best_ratio_diff = ratio_diff
				best_ratio = ratio
			elif ratio_diff == best_ratio_diff:
				if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
					best_ratio = ratio
		return best_ratio

	def dynamic_preprocess(self, image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
		orig_width, orig_height = image.size
		aspect_ratio = orig_width / orig_height

		# calculate the existing image aspect ratio
		target_ratios = set(
			(i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
			i * j <= max_num and i * j >= min_num)
		target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

		# find the closest aspect ratio to the target
		target_aspect_ratio = self.find_closest_aspect_ratio(
			aspect_ratio, target_ratios, orig_width, orig_height, image_size)

		# calculate the target width and height
		target_width = image_size * target_aspect_ratio[0]
		target_height = image_size * target_aspect_ratio[1]
		blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

		# resize the image
		resized_img = image.resize((target_width, target_height))
		processed_images = []
		for i in range(blocks):
			box = (
				(i % (target_width // image_size)) * image_size,
				(i // (target_width // image_size)) * image_size,
				((i % (target_width // image_size)) + 1) * image_size,
				((i // (target_width // image_size)) + 1) * image_size
			)
			# split the image
			split_img = resized_img.crop(box)
			processed_images.append(split_img)
		assert len(processed_images) == blocks
		if use_thumbnail and len(processed_images) != 1:
			thumbnail_img = image.resize((image_size, image_size))
			processed_images.append(thumbnail_img)
		return processed_images

	def load_image(self, image_file, input_size=448, max_num=12):
		image = Image.open(image_file).convert('RGB')
		transform = self.build_transform(input_size=input_size)
		images = self.dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
		pixel_values = [transform(image) for image in images]
		pixel_values = torch.stack(pixel_values)
		return pixel_values

	def batch_generate(self, conversations: list[list[(str, str, str)]]):
		"""
		WARNING!! HF batch inference on LlaVa models doesn't work properly (I don't know why tho) Use batches of 1 until fixed
		@param conversations:  [[(role, text, img_path), (role, text, img_path), ...], [...]] img_path can be None
		@return:
		"""

		if any(len(sublist) > 1 for sublist in conversations):
			self.show_warning(
				"WARNING!! Our implementation of InternVL3 doesn't support multiturn conversations yet.",
				"llava_batch_not_supported")
		generation_config = dict(max_new_tokens=self.max_new_tokens, do_sample=True)

		pixel_values_list = [self.load_image(os.path.join(self.img_dir, item[2]), max_num=12).to(self.precision).to(self.model.device) for sublist in conversations for item in sublist if item[2] is not None]

		num_patches_list = [pixel_val.size(0) for pixel_val in pixel_values_list]
		pixel_values = torch.cat(pixel_values_list, dim=0)

		questions = [item[1] for sublist in conversations for item in sublist]
		responses = self.model.batch_chat(self.tokenizer, pixel_values,
									 num_patches_list=num_patches_list,
									 questions=questions,
									 generation_config=generation_config)
		return questions, responses

class DocOwlModel(GenericVLM):
	DEFAULT_MODEL = "mPLUG/DocOwl2"
	SUPPORTED_MODELS = {
		"mPLUG/DocOwl2",
	}

	def __init__(self, base_model: str = DEFAULT_MODEL, max_new_tokens: int = 50, model=None, processor=None,
				 img_dir: str = "", precision=torch.float16, show_warnings: Literal['never', 'once', 'allways'] = 'once',
				 local_files_only:bool=False):
		self.precision = precision

		tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=False, local_files_only=local_files_only)
		model = AutoModel.from_pretrained(base_model, trust_remote_code=True, low_cpu_mem_usage=True,
											   torch_dtype=precision, device_map='auto', local_files_only=local_files_only)

		model.init_processor(tokenizer=tokenizer, basic_image_size=504, crop_anchors='grid_12')

		super().__init__(base_model=base_model, model=model, tokenizer=tokenizer, max_new_tokens=max_new_tokens,
						 img_dir=img_dir, show_warnings=show_warnings)

	def batch_generate(self, conversations: list[list[(str, str, str)]]):
		"""
		mPLUG/DocOwl2 does not provide a very extensive documentation, we won't even attempt to generate in batch for now
		@param conversations:  [[(role, text, img_path), (role, text, img_path), ...], [...]] img_path can be None
		@return:
		"""

		query = "what is this paper about? provide detailed information."
		images = [
			'./examples/docowl2_page0.png',
			'./examples/docowl2_page1.png',
			'./examples/docowl2_page2.png',
			'./examples/docowl2_page3.png',
			'./examples/docowl2_page4.png',
			'./examples/docowl2_page5.png',
		]
		messages = [{'role': 'USER', 'content': '<|image|>' * len(images) + query}]
		#answer = self.model.chat(messages=messages, images=images, tokenizer=self.tokenizer)

		input_texts = []
		generated_texts = []
		for conversation in conversations:
			messages = [{'role': 'USER', 'content': ('<|image|>' if message[2] is not None else '') + message[1]} for message in conversation]
			images = [item[2] for item in conversation if item[2] is not None]
			answer = self.model.chat(messages=messages, images=images, tokenizer=self.tokenizer)
			input_texts.append(messages[0]['content']) # We assume a single round in the conversation
			generated_texts.append(answer)

		return input_texts, generated_texts