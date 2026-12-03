"""Exercise the MLX-LM Qwen generation path without downloading weights."""
import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.models.qwen2 import Model, ModelArgs

mx.set_default_device(mx.gpu)
mx.random.seed(17)
args = ModelArgs(model_type="qwen2", hidden_size=64, intermediate_size=128,
                 num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                 rms_norm_eps=1e-6, vocab_size=64)
model = Model(args)
model.eval()
def sample():
    return [int(token) for token, _ in generate_step(mx.array([1, 2]), model, max_tokens=3)]

first = sample()
if len(first) != 3 or first != sample():
    raise RuntimeError("Tiny Qwen greedy generation failed")
print("MLX-LM smoke passed:", mx.device_info()["device_name"], first)
