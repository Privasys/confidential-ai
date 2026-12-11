# Qwen4's chat encoder, vendored into the image instead of run as remote code.
#
# tokenization_qwen4.py and encoding_qwen4.py are the files published with
# Qwen/Qwen4-35B-A3B-FP8 at revision 96ea0a8503cae69ab63ba4710bce595e50d2998e
# (Apache-2.0, see ../LICENSE), unchanged. They are in the image, so the image
# measurement covers them, and vLLM runs without --trust-remote-code: an
# auto_map in a downloaded snapshot is never executed.
#
# Importing this package registers Qwen4Tokenizer with transformers, so
# AutoTokenizer resolves the vendored tokenizer directory (whose
# tokenizer_config.json names "Qwen4Tokenizer" and carries no auto_map) to it.
from transformers import AutoTokenizer, PretrainedConfig

from .tokenization_qwen4 import Qwen4Tokenizer


class _VendoredQwen4TokenizerConfig(PretrainedConfig):
    # A private key: registering under Qwen4's own config class would change
    # what transformers picks for every qwen4 checkpoint.
    model_type = "privasys_vendored_qwen4_tokenizer"


AutoTokenizer.register(
    _VendoredQwen4TokenizerConfig, tokenizer_class=Qwen4Tokenizer, exist_ok=True
)

__all__ = ["Qwen4Tokenizer"]
