import importlib.util
import sys
from pathlib import Path


def _find_vllm_root() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("ERROR: vllm package not found in the active Python environment.")
    return Path(next(iter(spec.submodule_search_locations)))


def _apply_replacement(text: str, label: str, old: str, new: str) -> tuple[str, bool]:
    if old in text:
        return text.replace(old, new, 1), True
    print(f"WARNING: patch '{label}' did not match target snippet.")
    return text, False


def main() -> int:
    vllm_root = _find_vllm_root()
    buffer_path = vllm_root / "v1" / "worker" / "gpu" / "buffer_utils.py"
    states_path = vllm_root / "v1" / "worker" / "gpu" / "states.py"

    for p in (buffer_path, states_path):
        if not p.is_file():
            print(f"ERROR: expected vLLM file not found: {p}", file=sys.stderr)
            return 1

    content = buffer_path.read_text(encoding="utf-8")
    states_content = states_path.read_text(encoding="utf-8")

    results: list[tuple[str, bool]] = []

    # 1. Remove the UVA availability check that raises RuntimeError
    content, ok = _apply_replacement(
        content,
        "disable_uva_runtime_error",
        'if not is_uva_available():\n            raise RuntimeError("UVA is not available")',
        'if not is_uva_available():\n            pass',
    )
    results.append(("disable_uva_runtime_error", ok))

    # 2. Prevent UvaBuffer from trying to get a hardware UVA view, use a standard GPU tensor instead
    content, ok = _apply_replacement(
        content,
        "replace_uva_view_with_gpu_tensor",
        'self.uva = get_accelerator_view_from_cpu_tensor(self.cpu)',
        'self.uva = torch.zeros_like(self.cpu, device="cuda")',
    )
    results.append(("replace_uva_view_with_gpu_tensor", ok))

    # 3. Modify UvaBufferPool.copy_to_uva to manually copy the data to the GPU tensor
    original_copy = '''    def copy_to_uva(self, x: torch.Tensor | np.ndarray) -> torch.Tensor:
        self.buf = self._uva_bufs[self._idx]
        self._idx = (self._idx + 1) % len(self._uva_bufs)
        self.buf.np[: len(x)] = x
        return self.buf.uva[: len(x)]'''

    patched_copy = '''    def copy_to_uva(self, x: torch.Tensor | np.ndarray) -> torch.Tensor:
        self.buf = self._uva_bufs[self._idx]
        self._idx = (self._idx + 1) % len(self._uva_bufs)
        self.buf.np[: len(x)] = x
        self.buf.uva[:len(x)].copy_(self.buf.cpu[:len(x)], non_blocking=True)
        return self.buf.uva[: len(x)]'''

    content, ok = _apply_replacement(content, "copy_to_uva_async_copy", original_copy, patched_copy)
    results.append(("copy_to_uva_async_copy", ok))

    # 4. Modify states.py to disable uva_instead_of_gpu for StagedWriteTensor
    states_content, ok = _apply_replacement(
        states_content,
        "disable_uva_instead_of_gpu",
        'uva_instead_of_gpu=True',
        'uva_instead_of_gpu=False',
    )
    results.append(("disable_uva_instead_of_gpu", ok))

    matched = sum(1 for _, ok in results if ok)
    total = len(results)
    if matched == 0:
        print(f"ERROR: 0/{total} vLLM UVA patches matched in {vllm_root}; no files modified.", file=sys.stderr)
        return 1

    buffer_path.write_text(content, encoding="utf-8")
    states_path.write_text(states_content, encoding="utf-8")

    if matched < total:
        print(f"WARNING: Applied {matched}/{total} vLLM UVA patches in {vllm_root}.", file=sys.stderr)
        return 2

    print(f"vLLM UVA patching applied successfully ({matched}/{total}) in {vllm_root}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
