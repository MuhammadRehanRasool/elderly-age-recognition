#!/usr/bin/env bash
# Final pipeline: wait for training -> build -> execute -> rebuild with numbers (outputs merged) -> html + pdf
set -e
J=.venv/Scripts/jupyter.exe; PY=.venv/Scripts/python.exe
until [ -f outputs/custom_preds.npz ] && ! ps -ef | grep -q "[s]rc.train"; do sleep 15; done
echo "build $(date)"; $PY build_notebook.py
echo "execute $(date)"; $J nbconvert --to notebook --execute Assignment04_Report.ipynb --output _exec.ipynb --ExecutePreprocessor.timeout=3600 --ExecutePreprocessor.kernel_name=dl-a4
echo "rebuild $(date)"; $PY build_notebook.py --merge _exec.ipynb
echo "export $(date)"; $J nbconvert --to html Assignment04_Report.ipynb; $J nbconvert --to webpdf Assignment04_Report.ipynb
echo "done $(date)"
