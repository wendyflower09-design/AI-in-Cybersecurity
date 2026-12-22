"""Send compare_prompt.txt through the course model loader and inference function."""
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
import prompter

sys.path.insert(0, str(ROOT / "model_report"))
import main as model_report


def main():
    prompt = (ROOT / "data/training_v1/compare_prompt.txt").read_text(
        encoding="utf-8-sig"
    )
    with open(os.devnull, "w") as log_sink:
        with redirect_stdout(log_sink), redirect_stderr(log_sink):
            model = model_report.load_model(
                ROOT / "models/LFM2.5-350M.F16.gguf", n_ctx=4096, n_gpu_layers=0
            )
            try:
                answer = model_report.ask_model(
                    model, prompt, max_new_tokens=64, temperature=0.0
                )
            finally:
                model.close()
    print(answer)


if __name__ == "__main__":
    main()
