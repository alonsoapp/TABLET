import os
from typing import Literal, Type

#from model.ollama_endpoint import OllamaEndpoint
from model.vlm_models import LlavaModel, LlavaNextModel, PaliGemmaModel, MolmoModel, LlamaVLMModel, QwenVLModel, \
	InternVLModel, Llama4Model, DocOwlModel, GenericVLM, Gemma3Model

#from model.private_vlm_endpoints import OpenAIEndpoint, GoogleEndpoint, AnthropicEndpoint, OpenAIAsyncEndpoint, AnthropicAsyncEndpoint

"""
def get_vlm(base_model: str, max_gen_tokens: int = 50, img_dir: str = "", show_warnings: Literal['never', 'once', 'allways'] = 'once'):
	if base_model in LlavaModel.SUPPORTED_MODELS:
		return LlavaModel(base_model=base_model, max_new_tokens=max_gen_tokens, img_dir=img_dir, show_warnings=show_warnings)
	elif base_model in LlavaNextModel.SUPPORTED_MODELS:
		return LlavaNextModel(base_model=base_model, max_new_tokens=max_gen_tokens, img_dir=img_dir, show_warnings=show_warnings)
	#elif "ollama" in base_model:
	#	return OllamaEndpoint(base_model=base_model, img_dir=img_dir, show_warnings=show_warnings)
	elif base_model in PaliGemmaModel.SUPPORTED_MODELS:
		return PaliGemmaModel(base_model=base_model, max_new_tokens=max_gen_tokens, img_dir=img_dir, show_warnings=show_warnings)
	elif base_model in MolmoModel.SUPPORTED_MODELS:
		return MolmoModel(base_model=base_model, max_new_tokens=max_gen_tokens, img_dir=img_dir, show_warnings=show_warnings)
	elif base_model in LlamaVLMModel.SUPPORTED_MODELS:
		return LlamaVLMModel(base_model=base_model, max_new_tokens=max_gen_tokens, img_dir=img_dir, show_warnings=show_warnings)
	elif base_model in QwenVLModel.SUPPORTED_MODELS:
		return QwenVLModel(base_model=base_model, max_new_tokens=max_gen_tokens, img_dir=img_dir, show_warnings=show_warnings)
	elif base_model in InternVLModel.SUPPORTED_MODELS:
		return InternVLModel(base_model=base_model, max_new_tokens=max_gen_tokens, img_dir=img_dir, show_warnings=show_warnings)
	elif base_model in Llama4Model.SUPPORTED_MODELS:
		return Llama4Model(base_model=base_model, max_new_tokens=max_gen_tokens, img_dir=img_dir, show_warnings=show_warnings)
	elif base_model in DocOwlModel.SUPPORTED_MODELS:
		return Llama4Model(base_model=base_model, max_new_tokens=max_gen_tokens, img_dir=img_dir, show_warnings=show_warnings)
""
	elif base_model in GoogleEndpoint.SUPPORTED_MODELS:
		return GoogleEndpoint(base_model=base_model, img_dir=img_dir, show_warnings=show_warnings)
	elif base_model in OpenAIEndpoint.SUPPORTED_MODELS:
		return OpenAIEndpoint(base_model=base_model, img_dir=img_dir, show_warnings=show_warnings)
	elif base_model in AnthropicEndpoint.SUPPORTED_MODELS:
		return AnthropicEndpoint(base_model=base_model, img_dir=img_dir, show_warnings=show_warnings)

def get_async_vlm(base_model: str, max_gen_tokens: int = 50, img_dir: str = "", show_warnings: Literal['never', 'once', 'allways'] = 'once'):
	if base_model in OpenAIAsyncEndpoint.SUPPORTED_MODELS:
		return OpenAIAsyncEndpoint(base_model=base_model, max_new_tokens=max_gen_tokens, img_dir=img_dir, show_warnings=show_warnings)
	elif base_model in AnthropicAsyncEndpoint.SUPPORTED_MODELS:
		return AnthropicAsyncEndpoint(base_model=base_model, max_new_tokens=max_gen_tokens, img_dir=img_dir, show_warnings=show_warnings)
"""

VLM_MODEL_CLASSES: list[Type[GenericVLM]] = [
    LlavaModel,
    LlavaNextModel,
    PaliGemmaModel,
    MolmoModel,
    LlamaVLMModel,
    QwenVLModel,
    InternVLModel,
    Llama4Model,
    DocOwlModel,
	Gemma3Model
]

def get_vlm(base_model: str, max_gen_tokens: int = 50, img_dir: str = "", show_warnings: Literal['never', 'once', 'always'] = 'once', local_files_only=False) -> GenericVLM:
	"""
	Finds and instantiates the correct VLM model class for the given base_model.

	This function iterates through a list of registered VLM classes and checks
	if the requested base_model is supported by any of them.

	Args:
		base_model: The identifier for the model to load.
		max_gen_tokens: The maximum number of tokens to generate.
		img_dir: Directory for images.
		show_warnings: Controls warning visibility.

	Returns:
		An instance of the appropriate VLM model class.

	Raises:
		ValueError: If the base_model is not supported by any registered class.
	"""
	# Iterate over the available model classes
	for model_class in VLM_MODEL_CLASSES:
		# Check if the base_model is in the class's list of supported models
		if base_model in model_class.SUPPORTED_MODELS:
			# If a match is found, instantiate the class with the given arguments and return it.
			# Note: This assumes all model constructors accept these parameters.
			# I also corrected a bug from the original code where DocOwlModel was
			# instantiating Llama4Model instead of itself.

			# we assume we want to access the local model
			if local_files_only:
				base_model = os.path.join("/hf/models/", base_model)#.replace("/", "--"))

			return model_class(
				base_model=base_model,
				max_new_tokens=max_gen_tokens,
				img_dir=img_dir,
				show_warnings=show_warnings,
				local_files_only=local_files_only
			)

	# If the loop finishes without finding a suitable class, raise an error.
	raise ValueError(f"Model '{base_model}' is not supported by any of the available VLM classes.")