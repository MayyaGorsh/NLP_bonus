from pathlib import Path
import shutil
import sys
from google.protobuf.internal.encoder import _VarintBytes

sys.path.insert(0, "research/onnx_tools")
from onnx import TensorProto, helper


def number(stream):
    result = 0
    shift = 0
    while True:
        byte = stream.read(1)[0]
        result |= (byte & 127) << shift
        if byte < 128:
            return result
        shift += 7


if __name__ == "__main__":
    folder = Path("research/xlmr")
    dest = folder / "encoder.onnx"
    value = helper.make_tensor_value_info("/classifier/Gather_output_0", TensorProto.FLOAT, ["batch_size", 768]).SerializeToString()
    extra = _VarintBytes(12 * 8 + 2) + _VarintBytes(len(value)) + value
    with (folder / "model_quantized.onnx").open("rb") as src, dest.with_suffix(".part").open("wb") as out:
        # копируем веса небольшими блоками
        while True:
            pos = src.tell()
            tag = number(src)
            if tag == 58:
                size = number(src)
                out.write(_VarintBytes(tag) + _VarintBytes(size + len(extra)))
                while size:
                    chunk = src.read(min(size, 2**20))
                    if not chunk:
                        raise EOFError
                    out.write(chunk)
                    size -= len(chunk)
                out.write(extra)
                shutil.copyfileobj(src, out, length=2**20)
                break
            if tag % 8 == 0:
                number(src)
            elif tag % 8 == 2:
                size = number(src)
                src.seek(size, 1)
            else:
                raise ValueError(tag)
            end = src.tell()
            src.seek(pos)
            out.write(src.read(end - pos))
    dest.with_suffix(".part").replace(dest)
