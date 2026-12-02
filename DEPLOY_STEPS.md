# Cloud Deployment Guide (Works 24/7 with Laptop OFF)

This folder (`equity-regime-monitor-cloud`) is a **100% standalone copy** of your verified V2 Dual-Track Monitor (11 Stocks + 7 Crypto) with zero local Windows paths, pre-built `cache/v2_ref_snapshot.json` for instant boot, and an automated nightly GitHub Action (`00:25 UTC`).

---

## Step 1: Create a Free GitHub Repository & Push This Folder
1. Go to https://github.com/new and create a new repository (e.g., `regime-monitor-v2` — **Private** works on Streamlit Community Cloud for 1 free private app, or **Public** for unlimited free apps).
2. Open PowerShell inside this folder (`C:\Users\malbr\.gemini\antigravity\scratch\equity-regime-monitor-cloud`) and run:
   ```powershell
   git init
   git branch -M main
   git add .
   git commit -m "Initial verified V2 Dual-Track Regime Monitor"
   git remote add origin https://github.com/<YOUR-GITHUB-USERNAME>/<YOUR-REPO-NAME>.git
   git push -u origin main
   ```

## Step 2: Enable Nightly Auto-Refresh on GitHub
1. Open your GitHub repository in the browser -> click **Settings** -> **Actions** -> **General**.
2. Scroll down to **Workflow permissions** -> select **Read and write permissions** -> click **Save**.
3. *(Optional test)* Click the **Actions** tab -> **Nightly Closed-Bar Snapshot Refresh** -> **Run workflow** to trigger your first cloud refresh right away. After that, it runs automatically every night at **`00:25 UTC`** (zero tokens, laptop off).

## Step 3: Deploy Free on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with your GitHub account.
2. Click **Create app** -> select your repository (`<YOUR-REPO-NAME>`), branch `main`, and Main file path **`app.py`**.
3. Click **Deploy!** — in ~2 minutes you get your permanent `https://...streamlit.app` URL.

## Step 4: Pin on Your Android Tablet (Edge) & iPhone (Safari)
- **Android Tablet (Microsoft Edge):** Open your `https://...streamlit.app` link -> tap **`≡`** (bottom-right) -> **Add to phone / Add to home screen** -> **Add**. *(Delete the old `192.168.1.131:8502` icon.)*
- **iPhone (Safari):** Open your `https://...streamlit.app` link -> tap **Share** (`↑`) -> **Add to Home Screen** -> **Add**.
