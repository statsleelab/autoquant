"""Independently rebuild a fixed mixed layout and cross-check the oracle pipeline."""
import tempfile
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from mlx_lm.convert import convert
from mlx.utils import tree_flatten
from assets import paths
from closed_world import OUT,expected,score,read,save
from quant_trial import verify_model

code="468468"
spec=expected(code)
rows=read(OUT/"dev.json")
with tempfile.TemporaryDirectory(prefix="autoquant-check-") as tmp:
    path=Path(tmp)/"weights"
    convert(str(paths()[0]),str(path),quantize=True,q_group_size=64,q_bits=8,dtype="bfloat16",
            quant_predicate=lambda name,mod:dict(bits=spec[name],group_size=64,mode="affine"))
    model,_=load(str(path),lazy=False)
    verify_model(model,spec)
    actual=score(model,rows)
    stored=read(OUT/"oracle"/(code+".json"))
    byte_count=sum(v.nbytes for _,v in tree_flatten(model.parameters()))
    assert byte_count==stored["weight_bytes"]
    max_error=max(abs(a-b) for a,b in zip(actual["passage_nll"],stored["passage_nll"]))
    if max_error>1e-3 or abs(actual["nll"]-stored["nll"])>1e-6:
        raise RuntimeError("Mixed checkpoint and component assembly differ")
    save(OUT/"direct-check.json",dict(code=code,tensor_bytes=byte_count,verified_modules=len(spec),
        max_passage_nll_error=max_error,direct_nll=actual["nll"],assembled_nll=stored["nll"]))
    print("Direct mixed checkpoint verified")
