# VR Teleoperation for Dual SO-101 Arms (Windows)

Control two SO-101 robotic arms with your hands using a Meta Quest headset.
Runs natively on Windows - no ROS2, no Linux, no WSL.

> **Which code is this?** The folder is called `terra_vr/` on *every* branch -
> the branch decides what's inside it. This README says **(Windows)** in its
> title, so you're on `windows_version` and looking at the Windows code.
> Confirm any time with `git branch --show-current`.

```
Your hands -> Quest headset -> Wi-Fi -> Windows PC -> USB -> two SO-101 arms
```

**The whole setup is 5 steps.** Do them in order.

| Step | What you do |
|---|---|
| [1](#step-1--install) | Install Python, the libraries, and clone this repo |
| [2](#step-2--run-setup_and_launchpy) | Run `setup_and_launch.py` - sets up the arms |
| [3](#step-3--start-the-vr-headset-app) | Start the app on your Quest headset |
| [4](#step-4--calibrate-your-hand-movement) | Run `ik_control.py --calibrate` - sets your movement range |
| [5](#step-5--teleoperate) | Run `ik_control.py` - control the arms |

Steps 1, 2 and 4 are one-time. After that, every session is just Step 2 and
Step 5.

---

## What you need

**Hardware**
- 2 x SO-101 follower arms + 2 USB cables
- A Meta Quest headset (Quest 2 / 3 / Pro)
- A Wi-Fi network - **the Quest and the PC must be on the same one**
- A Windows 10 or 11 PC

**Before you start:** clear the space around the arms. They follow your hands
at full speed and can swing through their whole reach. Keep the USB cables
slack.

---

## Step 1 - Install

### 1a. Get the code

```bat
git clone https://github.com/orionsees/terra_vr.git
cd terra_vr
git checkout windows_version
cd terra_vr\src
```

> **Don't skip the `git checkout`.** A fresh clone puts you on the `main`
> branch, which has a `terra_vr\` folder too - but it holds the **Linux**
> code. The `cd` will still succeed, and the scripts will then fail in
> confusing ways. The folder name is identical on both branches; only the
> branch differs.
>
> To confirm you're on the right branch, run `git branch --show-current`. It
> should print `windows_version`. The README inside the folder always names
> the platform in its title.

> **Stay in the `src` folder.** Every command below runs from here. If you run
> them from anywhere else you'll get `ModuleNotFoundError: No module named 'bus'`.

Make a note of where you cloned it - you'll need this path again in Step 4.

### 1b. Install Miniforge, then make a Python environment

Download and install **Miniforge** (or Miniconda) if you don't have it. Then
open the **Miniforge Prompt** and run:

```bat
conda create -n lerobot python=3.12 -y
conda activate lerobot
```

Your prompt should now start with `(lerobot)`. If it doesn't, run
`conda activate lerobot` again.

> You need conda specifically - the next step won't work with plain pip.

### 1c. Install pybullet

```bat
conda install -c conda-forge pybullet -y
```

> **Do not `pip install pybullet`.** There's no ready-made pip version for
> Windows, so pip tries to compile it from scratch and fails with a screen full
> of compiler errors. The conda version above just works.

### 1d. Install the other libraries

```bat
cd ..
pip install -r requirements.txt
cd src
```

That installs pyserial, numpy, scipy, matplotlib and hand-tracking-sdk.

### 1e. Install lerobot

```bat
pip install lerobot
```

This is what calibrates your arms in Step 2. It's a big download (it includes
PyTorch), so give it time.

### Check that Step 1 worked

```bat
python -c "import serial, numpy, scipy, matplotlib, pybullet, hand_tracking_sdk; print('libraries OK')"
python -c "import bus, so101, ik_control; print('code OK')"
lerobot-calibrate --help
```

All three should run without errors. If the second one fails, you're not in the
`src` folder.

---

## Step 2 - Run `setup_and_launch.py`

Plug both arms into USB and turn them on. Then:

```bat
python setup_and_launch.py --no-teleop
```

This one script does all the arm setup for you. It asks you a few questions -
here they are in order.

### Question 1: `Run full setup? [y/N]`

**Type `y` and press Enter.**

> **Warning:** The default here is **No**, and No would make it reuse the COM ports saved
> in this repo - which are the original author's, not yours. On your first run
> you must type `y`.

### Question 2: Which USB port each arm is on

It will say:

```
Connect the Left Arm USB cable, then press ENTER ...
```

Unplug that arm, press Enter, then plug it back in. The script watches which
port appears and works it out for you. Repeat for the right arm.

> **Don't try to type a port number yourself.** Windows shows lots of COM ports
> that aren't your arms - on the development PC, COM3 through COM18 were all
> Bluetooth and the arms were COM19 and COM20. Letting the script detect it is
> the only reliable way.

### Question 3: `Re-calibrate? [y/N]` (asked once per arm)

**Type `y` and press Enter, for both arms.**

> **Warning:** The default here is also **No**. This repo ships with calibration files
> that belong to the original author's arms. Those numbers depend on exactly how
> each servo was assembled, so using them on your arms means every angle is
> wrong - a servo can drive itself hard into its end stop, overheat, and strip
> its gears.
>
> **Type `y` unless you already calibrated these exact arms.**

Calibration walks you through moving each joint to its limits. It takes a few
minutes per arm and only has to be done once.

### Question 4: `Has your PC's IP changed? [y/N]`

**Just press Enter.** The default (`0.0.0.0`) works on every PC and never needs
changing.

> This is *not* the IP you type into the headset. That one comes next, in
> Step 3.

### When it's done

You'll see:

```
============================================================
  Setup complete - teleoperation NOT started (--no-teleop)
============================================================
  Leave THIS terminal open. Ctrl+C here shuts everything down.
```

**Leave this window open.** It's running the arm connections and waiting for
your headset. Everything else happens in a second terminal.

---

## Step 3 - Start the VR headset app

### 3a. Find your PC's IP address

Open a **new** terminal and run:

```bat
ipconfig
```

Look for **IPv4 Address** under your Wi-Fi adapter. It looks like
`192.168.1.42`. Write it down - you'll type it into the headset.

```
Wireless LAN adapter Wi-Fi:
   IPv4 Address. . . . . . . . . . . : 192.168.1.42     <-- this one
```

### 3b. Allow the connection through Windows Firewall

Windows blocks the headset by default, and it fails silently - everything looks
fine but no hand data arrives. Open **PowerShell as Administrator** and run this
once:

```powershell
New-NetFirewallRule -DisplayName "terra_vr hand tracking" -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow
```

### 3c. Set up the headset

1. Put on the headset and connect it to **the same Wi-Fi as your PC**.
2. Turn on hand tracking: **Settings -> Movement Tracking -> Hand Tracking**.
3. Install and open the **Hand Tracking Streamer** app.
4. In the app, enter:
   - **IP address:** the one you found in 3a (e.g. `192.168.1.42`)
   - **Port:** `8000`
   - **Mode:** TCP
5. Start streaming.

Look back at your Step 2 terminal - you should see hand tracking data start
arriving.

---

## Step 4 - Calibrate your hand movement

This teaches the system which way you move and how far you can reach. Do it
once.

Open a **second terminal**:

```bat
conda activate lerobot
cd <where-you-cloned-it>\terra_vr\terra_vr\src
python ik_control.py --calibrate
```

The arms don't move during this step - it only reads your hand.

### What it asks you to do

You'll make **7 movements**, pressing Enter after each one:

| | Movement |
|---|---|
| **Start** | Hold your hand still in a comfortable resting position |
| **1** | Push your hand **forward** (away from you) |
| **2** | Pull your hand **backward** (toward you) |
| **3** | Move your hand **right** |
| **4** | Move your hand **left** |
| **5** | Raise your hand **up** |
| **6** | Lower your hand **down** |

**How to move properly:**

- **Return to your resting position between each movement.**
- **Move in one direction at a time.** For "forward", only go forward - don't
  drift up or sideways. Clean single-direction movements give better results.
- **Move as far as you comfortably can - this is the important part.**

> ### Why "as far as you can" matters
>
> These 6 movements define a **box** that your arm control lives inside. The arm
> can never reach further than you reached here.
>
> Move only 5 cm and your arms will barely move at all, no matter how much you
> wave your hands later. Stretch out to your full comfortable reach and you get
> the full workspace.
>
> The box is also a safety net - it stops a sudden hand movement from throwing
> the arm across the table. You can re-run this step any time to resize it.

Each movement must be at least 3 cm or it'll ask you to redo it.

### When it's done

It prints your movement box and saves it:

```
  Workspace bounds (VR delta from neutral):
    VR_X  [-0.4183, +0.3047] m
    ...
  Calibration complete!  Run without --calibrate to start control.
```

If you see `WARNING: two arm axes share the same VR axis`, your movements
were too similar to each other. Run it again and move more deliberately in one
clean direction at a time.

---

## Step 5 - Teleoperate

In the same second terminal:

```bat
python ik_control.py
```

**Hold both hands in a comfortable resting position as you press Enter.** The
first thing it sees becomes your "home", and everything is measured from there.

When you see this, the arms are live:

```
[ik_control] [left] Reference latched: [...]
[ik_control] [right] Reference latched: [...]
```

Now move your hands and the arms follow. **Pinch your thumb and index finger
together to close the gripper**, spread them to open it.

**Move slowly at first.**

### For your very first run, start gentle

```bat
python ik_control.py --side left --scale 0.5
```

That's one arm only, moving at half your hand's speed. Once you're comfortable,
run the plain `python ik_control.py` for both arms.

**Useful options:**

| Option | What it does |
|---|---|
| `--side left` | Control only the left arm (or `right`) |
| `--scale 0.7` | Arm moves 70% as far as your hand - use if it overshoots |
| `--max-delta 0.02` | Slower, smoother reactions |

---

## Stopping

Press **Ctrl+C** in the second terminal first, then **Ctrl+C** in the Step 2
terminal.

You can also stop teleoperation from inside the headset - tap the **menu button**
that appears on your left hand.

> If you close the Step 2 terminal first, the arm connections can be left
> running and will block the USB ports next time. To clear them, run this in
> PowerShell:
> ```powershell
> Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*so101_bridge_*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
> ```

**The arms stay stiff after you stop** - the servos hold their last position.
Switch the arms off to relax them.

---

## Running it again later

Steps 1 and 4 are done forever. A normal session is:

```bat
:: Terminal 1
python setup_and_launch.py --no-teleop
::   -> "Run full setup?"  press Enter (N) to reuse your saved ports
::   -> "Has your PC's IP changed?"  press Enter

:: Start the headset app  (Step 3c)

:: Terminal 2
python ik_control.py
```

Only re-run the full setup if you plug the arms into different USB ports.

---

## If something goes wrong

**`ModuleNotFoundError: No module named 'bus'`**
You're not in the `src` folder. `cd` into it.

**The arms don't move at all, and there are no errors**
No hand data is reaching the PC. Check, in order:
1. Is the headset app running and streaming?
2. Is the headset on the same Wi-Fi as the PC?
3. Did you type the right IP into the app? Re-check with `ipconfig`.
4. Did you add the firewall rule in Step 3b?

**`could not open port 'COM19'`**
An old session is still holding the USB port. Use the `Stop-Process` command in
the [Stopping](#stopping) section, then try again.

**The arms move but stop way too early**
Your movement box from Step 4 is too small. Re-run
`python ik_control.py --calibrate` and reach much further this time.

**`[ik_control] No calibration file`**
You skipped Step 4. Run `python ik_control.py --calibrate`.

**A joint slams into its end stop, or a servo gets hot**
Turn the arms off immediately. This means the arm calibration doesn't match your
hardware - you probably pressed Enter instead of typing `y` at
`Re-calibrate? [y/N]` in Step 2. Re-run Step 2 and type `y` this time.

**`lerobot-calibrate` is not recognised**
Step 1e didn't finish. Run `pip install lerobot` again.

**pybullet errors about a compiler / Visual C++**
You pip-installed it. Fix it with:
```bat
pip uninstall pybullet -y
conda install -c conda-forge pybullet -y
```

**The arms move the wrong way**
Your movement box was recorded with confusing motions. Re-run Step 4, moving
clearly in one direction at a time.

---

## Safety

- **Type `y` at both prompts in Step 2.** Skipping calibration is the main way
  this hardware gets damaged.
- **Reach far during Step 4.** The movement box is what keeps a sudden hand
  motion from flinging the arm.
- **Keep the table clear.** The arms follow your hands, not what's in the way.
- **Know how to stop:** Ctrl+C in both terminals, and keep the arms' power
  switch within reach.
- **Start with `--side left --scale 0.5`** on your first run.

---

## Extra tools (optional)

Run these from `src` while Step 2 is running.

| Command | What it does |
|---|---|
| `python check_torque.py --watch` | Live view of how hard each servo is working. Anything showing **RISK** means a servo is straining - stop and check. |
| `python zero_arms.py` | Move both arms back to their neutral position |
| `python wrist_plot.py` | Live graph of your hand tracking - useful to confirm the headset is connected |
| `python test_so101.py --port COM19` | Test one arm over USB with no VR involved |

---

## Questions?

Something not working, or want to suggest an improvement? Get in touch:

**\<Sarthak Jain>** - \<sarthak.jain@e-yantra.org>
**\<Sahil Shinde>** - \<sahil.shinde@e-yantra.org>

You can also open an issue on the GitHub repo.
