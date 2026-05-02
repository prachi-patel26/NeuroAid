# NeuroAid Demo Startup Guide

This file is the fastest way to start the local NeuroAid review demo.

---

## 1. Open PowerShell In The Repo

```powershell
cd D:\Projects\AI-Projects\NeuroAid
```

---

## 2. Activate Conda

If Conda is not active yet:

```powershell
conda activate neuroaid-demo
```

If that fails, initialize Conda for PowerShell once:

```powershell
conda init powershell
```

Then close PowerShell, open it again, return to the repo, and run:

```powershell
conda activate neuroaid-demo
```

---

## 3. Confirm Python

```powershell
python -V
```

You should see Python 3.11.x or a similarly supported version.

---

## 4. Run The Streamlit App

```powershell
streamlit run app.py
```

---

## 5. Open The Demo

After startup, open:

```text
http://localhost:8501
```

---

## 6. Optional Shortcuts

Windows batch shortcut:

```powershell
run_demo.bat
```

Git Bash / Linux / WSL shortcut:

```bash
./run_demo.sh
```

---

## 7. Docker Status

Docker support is prepared in the repository, but it is optional for the current review/demo.

For now, the recommended path is:

- use the Conda environment
- run Streamlit locally
- use Docker later for packaging/deployment

---

## 8. Recommended Review Flow

1. Open **Training Dashboard**
2. Show **Latest Run JSON / Markdown** downloads
3. Show **Parkinson's Audio Benchmark**
4. Show **Depression Vision Benchmark** and explain the class-imbalance limitation
5. Go to **Audio Input**
6. Run **Bundled Demo Sample**
7. Close by explaining the CI/CD and deployment scaffold

---

## 9. If Something Breaks

### Reinstall lightweight demo dependencies

```powershell
pip install -r requirements-server.txt
```

### Quick PyTorch check

```powershell
python -c "import torch; print(torch.__version__)"
```

### If Streamlit is missing

```powershell
pip install streamlit
```

---

## 10. One-Line Startup

```powershell
conda activate neuroaid-demo
streamlit run app.py
```
