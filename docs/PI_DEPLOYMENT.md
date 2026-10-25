# Raspberry Pi deployment and TV startup

This guide documents the current four-model Streamlit application. The verified device is a Raspberry Pi 3 Model B running Debian 13 ARM64 and Python 3.13.5. The deployed app passed a four-model offline test and an actual reboot on 25 October 2026.

## 1. Check the target

```bash
uname -m
python3 --version
cat /etc/os-release
```

The Python 3.13 offline bundle requires `aarch64`, CPython 3.13, and glibc 2.28 or newer. Python 3.11 wheels cannot be installed into Python 3.13. A working OS, Python standard library, storage, and desktop/browser are prerequisites; the offline installer does not provision the OS.

## 2. Install a prepared offline bundle

Transfer `brain_ct_pi3_offline_py313.zip` to the Pi. Extract to a fresh folder so an existing installation remains available:

```bash
python3 -m zipfile -e ~/brain_ct_pi3_offline_py313.zip ~/brainct-current
cd ~/brainct-current/brainct-pi3
bash setup_offline.sh
cat pi-self-test.json
bash run_offline.sh
```

Wait for installation and self-test to finish successfully. Stop this manual server with `Ctrl+C` before installing an automatic service.

The bundle includes a private `.venv`, local wheels, hash-pinned dependencies, four TFLite models, and a sample image. `pi/install_offline.py` creates a venv without ensurepip and bootstraps pip from its bundled wheel. Pip runs with `--no-index`, `--only-binary`, and `--require-hashes`.

The test blocks Python socket/DNS access, runs all models, checks that TensorFlow was not imported, and records wall time and process peak RSS. A killed or failed test is not a successful installation.

## 3. Alternative: install from source with internet

For a fresh compatible ARM64 Python 3.13 device that already has venv/ensurepip support:

```bash
git clone https://github.com/MADESH-KG/Brain-CT-Edge-AI.git
cd Brain-CT-Edge-AI
python3 -m venv .venv
.venv/bin/python -m pip install -r pi/requirements-pi3-py313.txt
BRAINCT_REQUIRE_LITE_RUNTIME=1 BRAINCT_THREADS=1 \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BRAINCT_MAX_PIXELS=1048576 \
  .venv/bin/python -m streamlit run app/brain_ct_app.py \
  --server.address=0.0.0.0 --server.port=8501 --server.headless=true \
  --server.maxUploadSize=10 --browser.gatherUsageStats=false
```

Dependency installation needs internet in this method; inference uses local models. The offline preflight expects a built bundle manifest/sample, so `pi/check_device.py --self-test` is intended for the prepared bundle, not an unprepared source clone.

## 4. Prepare the offline delivery on a connected PC

The repository includes the builder, target requirements, and model files. It excludes generated wheelhouses and the large ZIP. With the PC development environment and original sample dataset available:

```powershell
.\venv\Scripts\python.exe -m pip download --only-binary=:all: --platform manylinux_2_28_aarch64 --platform manylinux_2_27_aarch64 --platform manylinux_2_17_aarch64 --platform manylinux2014_aarch64 --implementation cp --python-version 3.13 --abi cp313 --abi abi3 --abi none --dest deployment\pi3_wheelhouse_cp313 -r pi\requirements-pi3-py313.txt
.\venv\Scripts\python.exe deployment\build_pi3_offline_bundle.py --python-version 3.13
```

The builder checks wheel platform names, records SHA-256 hashes and exact versions, copies the inference source/models, creates a sample brain-window PNG from the expected local DICOM sample, and writes `brain_ct_pi3_offline_py313.zip`. Its sample source is `dataset/stroke_source/Brain_Stroke_CT_Dataset/Bleeding/DICOM/10049.dcm`; it is not fetched automatically. Respect dataset redistribution terms when sharing a prepared sample.

Offline resolution and archive integrity are host checks. A newly prepared delivery still needs its own physical-device test. Builder manifest `device_verified: false` is intentional; building on a PC does not verify a new device.

## 5. Configure one systemd app service

Run these commands from the installed application root (the folder containing `app/` and `.venv/`) as the intended desktop user. Paths below are expanded when the service file is created.

```bash
app_root="$(pwd)"
app_user="$(id -un)"
test -x "$app_root/.venv/bin/python"
test -f "$app_root/app/brain_ct_app.py"
startup_backup="$HOME/brainct-startup-backup-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$startup_backup"
for unit_name in brainct-ai.service brainct-streamlit.service brainct-web.service; do
  if [ -f "/etc/systemd/system/$unit_name" ]; then
    sudo cp -a "/etc/systemd/system/$unit_name" "$startup_backup/"
  fi
done
systemctl list-unit-files | grep -Ei 'brain|streamlit|kiosk'
```

Inspect existing services before changing them. On the upgraded project device, the following two names were duplicate/legacy project services and were disabled:

```bash
sudo systemctl disable --now brainct-streamlit.service brainct-web.service
```

On a fresh device those services may not exist; omit that command. Create the app service:

```bash
sudo tee /etc/systemd/system/brainct-ai.service >/dev/null <<EOF
[Unit]
Description=Brain CT Edge AI - current blue UI
After=local-fs.target
StartLimitIntervalSec=0

[Service]
Type=simple
User=$app_user
WorkingDirectory=$app_root
Environment=PYTHONUNBUFFERED=1
Environment=BRAINCT_REQUIRE_LITE_RUNTIME=1
Environment=BRAINCT_THREADS=1
Environment=BRAINCT_MAX_PIXELS=1048576
Environment=OPENBLAS_NUM_THREADS=1
Environment=OMP_NUM_THREADS=1
ExecStart=$app_root/.venv/bin/python -m streamlit run app/brain_ct_app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true --server.maxUploadSize=10 --browser.gatherUsageStats=false
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
sudo systemd-analyze verify /etc/systemd/system/brainct-ai.service
sudo systemctl daemon-reload
sudo systemctl enable brainct-ai.service
sudo systemctl restart brainct-ai.service
curl -fsS http://127.0.0.1:8501/_stcore/health
```

The server may need several seconds before the health endpoint returns `ok`. Check `journalctl -u brainct-ai.service` if it fails. Use installation paths without spaces for this service example.

## 6. Open the TV browser automatically

A desktop session, Chromium, and `curl` must already be installed. Configure Raspberry Pi desktop auto-login through the OS settings; systemd can start the server without a logged-in desktop, but a TV browser needs the graphical session.

Preserve an existing launcher, then create a desktop autostart entry:

```bash
mkdir -p ~/.config/autostart
if [ -f ~/.config/autostart/brainct-display.desktop ]; then
  cp -a ~/.config/autostart/brainct-display.desktop "$startup_backup/"
fi
cat > ~/.config/autostart/brainct-display.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=Brain CT AI Display
Comment=Open Brain CT Edge AI automatically
Exec=/bin/bash -c 'until curl -sf http://localhost:8501/_stcore/health >/dev/null 2>&1; do sleep 2; done; exec chromium --kiosk --noerrdialogs --disable-infobars http://localhost:8501'
Terminal=false
X-GNOME-Autostart-enabled=true
EOF
```

The existing device's XDG launcher and `rpd-labwc` desktop auto-login were preserved and verified. Desktop autostart behavior may differ on another OS image. Only one project browser launcher should run.

## 7. Verify and maintain

```bash
sudo reboot
```

After the reboot:

```bash
systemctl is-enabled brainct-ai.service
systemctl is-active brainct-ai.service
curl -fsS http://127.0.0.1:8501/_stcore/health
ps -eo args | grep '[s]treamlit'
ps -eo args | grep '[c]hromium.*--kiosk'
journalctl -b -u brainct-ai.service --no-pager -n 40
```

Confirm one intended Streamlit server, the current app path, no application errors, and the blue upload UI on the TV. Inference can also be accessed at `http://PI_LOCAL_IP:8501` from the LAN. The default app has no authentication or TLS.

For an update, prepare/test a fresh folder, back up the service, change its `WorkingDirectory`/`ExecStart`, reload systemd, restart, and verify before retiring the old folder. Editing the original `brain_ct_app_pi.py` does not update the new deployment.

For recovery, stop `brainct-ai.service`, restore its prior service file from the backup, run `sudo systemctl daemon-reload`, and restart the restored service. Re-enable only the service needed by that prior installation; avoid recreating the previous port conflict.
