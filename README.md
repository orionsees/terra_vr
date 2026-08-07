# VR Teleoperation for Dual SO-101 Arms (Linux)

Control two SO-101 robotic arms with your hands using a Meta Quest headset.
Runs on Ubuntu 22.04. The scripts talk to each other over a lightweight local
TCP bus (`bus.py`), so the whole pipeline is plain Python processes.

> **Which code is this?** The folder is called `terra_vr/` on *every* branch -
> the branch decides what's inside it. This README says **(Linux)** in its
> title, so you're on `main` and looking at the Linux code. Confirm any time
> with `git branch --show-current`.

```
Your hands -> Quest headset -> Wi-Fi -> Ubuntu PC -> USB -> two SO-101 arms
```

**The whole setup is 5 steps.** Do them in order.

| Step | What you do |
|---|---|
| [1](#step-1---install) | Install Python and the libraries, fix serial permissions |
| [2](#step-2---run-setup_and_launchpy) | Run `setup_and_launch.py` - sets up the arms |
| [3](#step-3---start-the-vr-headset-app) | Start the app on your Quest headset |
| [4](#step-4---calibrate-your-hand-movement) | Run `ik_control.py --calibrate` - sets your movement range |
| [5](#step-5---teleoperate) | Run `ik_control.py` - control the arms |

Steps 1, 2 and 4 are one-time. After that, every session is just Step 2 and
Step 5.

---

## What you need

**Hardware**
- 2 x SO-101 follower arms + 2 USB cables
- A Meta Quest headset (Quest 2 / 3 / Pro)
- A Wi-Fi network - **the Quest and the PC must be on the same one**
- A PC running Ubuntu 22.04 (20.04 and 24.04 also work)

**Before you start:** clear the space around the arms. They follow your hands
at full speed and can swing through their whole reach. Keep the USB cables
slack.

---

## Step 1 - Install

### 1a. Get the code

```bash
git clone https://github.com/orionsees/terra_vr.git
cd terra_vr/terra_vr/src
```

> **Stay on the `main` branch.** That's what a fresh clone gives you, and it's
> the branch with the Linux scripts. `windows_version` has a `terra_vr/` folder
> too - same name, but it holds the Windows code, so none of the commands below
> will work there. Check with `git branch --show-current` - it should print
> `main`.

> **Stay in the `src` folder.** Every command below runs from here. If you run
> them from anywhere else you'll get `ModuleNotFoundError: No module named 'bus'`.

Make a note of where you cloned it - you'll need this path again in Step 4.

### 1b. Give yourself permission to use the USB ports

On Linux, serial devices belong to the `dialout` group and your user isn't in it
by default. Without this, every arm connection fails with
`Permission denied: '/dev/ttyACM0'`.

```bash
sudo usermod -aG dialout $USER
```

**Then log out and log back in.** Group changes don't apply to shells that are
already open. Check it worked:

```bash
groups | grep dialout
```

If `dialout` doesn't appear, you haven't logged out and back in yet.

### 1c. Install Miniforge, then make a Python environment

Download and install **Miniforge** (or Miniconda) if you don't have it. Then:

```bash
conda create -n lerobot python=3.12 -y
conda activate lerobot
```

Your prompt should now start with `(lerobot)`. If it doesn't, run
`conda activate lerobot` again.

> **Use Python 3.12, not 3.10.** The `environment.yml` one level up
> (`../environment.yml`) pins
> Python 3.10 - that env works for the tracking scripts but lerobot (Step 1e)
> requires 3.12 or newer and will refuse to install. `environment.yml` also
> ships without pybullet and pyserial, so it can't run the controllers as-is.
> A fresh 3.12 env is the path of least resistance.

### 1d. Install pybullet, then the other libraries

```bash
conda install -c conda-forge pybullet -y
pip install pyserial numpy scipy matplotlib hand-tracking-sdk
```

> **Prefer the conda build of pybullet.** `pip install pybullet` compiles it
> from source, which takes several minutes and fails outright if you don't have
> a toolchain. If you want the pip version anyway, install
> `sudo apt install build-essential python3-dev` first.

### 1e. Install lerobot

```bash
pip install lerobot
```

This is what calibrates your arms in Step 2. It's a big download (it includes
PyTorch), so give it time.

### Check that Step 1 worked

```bash
python3 -c "import serial, numpy, scipy, matplotlib, pybullet, hand_tracking_sdk; print('libraries OK')"
python3 -c "import bus, so101, ik_control; print('code OK')"
ls ../urdf/
lerobot-calibrate --help
groups | grep dialout
```

All five should succeed. If the second one fails, you're not in the `src`
folder. `ls ../urdf/` should list `so101_follower.urdf` and
`so101_follower_pybullet.urdf` - the controllers load these at startup.

> **The missing `.stl` meshes don't matter.** `so101_follower.urdf` refers to a
> set of meshes that aren't in the repo, but `ik_control.py` strips every mesh
> out of the URDF before loading it - it only needs the joint geometry. The
> `_pybullet` variant has no meshes at all.

---

## Step 2 - Run `setup_and_launch.py`

Plug both arms into USB and turn them on. Then:

```bash
python3 setup_and_launch.py
```

This one script does all the arm setup for you. It asks you a few questions -
here they are in order.

### Question 1: `Run full setup? [y/N]`

**Type `y` and press Enter.**

> **Warning:** The default here is **No**, and No would make it reuse the USB
> ports saved in this repo - which are the original author's, not yours. On your
> first run you must type `y`.

### Question 2: Which USB port each arm is on

It will say:

```
Connect the Left Arm USB cable, then press ENTER ...
```

Unplug that arm, press Enter, then plug it back in. The script watches
`/dev/ttyACM*` and `/dev/ttyUSB*` and works out which one appeared. Repeat for
the right arm.

> **Don't try to type a port path yourself.** `/dev/ttyACM0` and `/dev/ttyACM1`
> get handed out in whatever order the arms were plugged in, and they swap
> between reboots. Letting the script detect it is the only reliable way.

> If a port shows up and then vanishes a few seconds later, see
> [brltty](#a-port-appears-then-disappears-a-few-seconds-later) in the
> troubleshooting section - this bites on Ubuntu 22.04 specifically.

### Question 3: `Re-calibrate? [y/N]` (asked once per arm)

**Type `y` and press Enter, for both arms.**

> **Warning:** The default here is also **No**. This repo ships with calibration
> files (`config/left_arm.json`, `config/right_arm.json`) that belong to the
> original author's arms. Those numbers depend on exactly how each servo was
> assembled, so using them on your arms means every angle is wrong - a servo can
> drive itself hard into its end stop, overheat, and strip its gears.
>
> **Type `y` unless you already calibrated these exact arms.**

Calibration walks you through moving each joint to its limits. It takes a few
minutes per arm and only has to be done once.

> The script handles the arm re-appearing on a different port afterwards -
> `lerobot-calibrate` often causes the USB device to re-enumerate. You'll see
> `Arm re-enumerated on /dev/ttyACM2` or similar. That's normal.

### Question 4: `Has your PC's IP changed? [y/N]`

```
  Current VR headset TCP host: 0.0.0.0
  Has your PC's IP changed? [y/N]:
```

**Just press Enter.** `0.0.0.0` means "listen on all my network interfaces", so
it keeps working no matter what IP your PC gets. You never need to change it.

If you do answer `y`, it asks for the new address and pressing Enter there puts
it back to `0.0.0.0`:

```
  Enter new IP [0.0.0.0]:
```

> This is *not* the IP you type into the headset. That one comes next, in
> Step 3. This question is only about which of *your PC's* network interfaces to
> listen on; the headset dials in to your LAN IP either way.

> Pinning a specific IP here only narrows what can reach the listener - and it
> breaks the moment your router hands your PC a different address. Leave it on
> `0.0.0.0` unless you have a reason to restrict it.

### When it stops at the ENTER prompt

You'll see the bridges start, then:

```
  Bridges and VR publisher are running.
  Position BOTH arms with shoulder_pan at 0° (centre), then press ENTER to start teleoperation...
```

**Stop here. Do not press Enter.**

Everything you need is already running - both arm bridges and the VR listener.
Pressing Enter would start a *second*, simpler controller that fights with the
one you're about to use in Step 5. (If you'd rather use that simpler mode, see
[the appendix](#appendix---the-built-in-2-dof-teleop-bridge).)

While you're here, centre both arms by hand so `shoulder_pan` is pointing
straight forward. It makes the IK's home position sensible.

**Leave this terminal open and sitting at that prompt.** Everything else happens
in a second terminal.

> Ctrl+C at this prompt kills the script but **leaves the arm bridges running**
> as orphans holding the USB ports. If that happens, clean up with
> `pkill -f so101_bridge_` before you try again.

---

## Step 3 - Start the VR headset app

### 3a. Find your PC's IP address

Open a **new** terminal and run:

```bash
hostname -I
```

The first address it prints is usually the one you want - it looks like
`192.168.1.42`. Write it down; you'll type it into the headset.

If you have several interfaces and want to be sure which is Wi-Fi:

```bash
ip -4 addr show
```

```
3: wlp3s0: <BROADCAST,MULTICAST,UP,LOWER_UP> ...
    inet 192.168.1.42/24 brd ...        <-- this one
```

### 3b. Open port 8000 if you have a firewall

Ubuntu ships with `ufw` **inactive**, so most people need to do nothing. Check:

```bash
sudo ufw status
```

If it says `inactive`, skip this. If it's `active`, allow the port - otherwise
the headset is blocked silently and everything looks fine but no hand data
arrives:

```bash
sudo ufw allow 8000/tcp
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
arriving. If you see nothing, jump to
[the arms don't move at all](#the-arms-dont-move-at-all-and-there-are-no-errors).

---

## Step 4 - Calibrate your hand movement

This teaches the system which way you move and how far you can reach. Do it
once.

Open a **second terminal**:

```bash
conda activate lerobot
cd <where-you-cloned-it>/terra_vr/terra_vr/src
python3 ik_control.py --calibrate
```

The arms don't move during this step - it only reads your hand. It uses your
**left** wrist by default (`--cal-side right` to use the other), and the result
applies to both arms.

> A `config/vr_frame.json` already exists in this repo - it's the original
> author's reach, not yours. This step overwrites it.

### What it asks you to do

You'll make **7 movements**, pressing Enter after each one:

| | Movement |
|---|---|
| **Step 0** | Hold your hand still in a comfortable resting position |
| **1a** | Push your hand **forward** (away from you, toward the arm) |
| **1b** | Pull your hand **backward** (toward you) |
| **2a** | Move your hand **right** |
| **2b** | Move your hand **left** |
| **3a** | Raise your hand **up** |
| **3b** | Lower your hand **down** |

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

Each movement must be at least 3 cm or it'll ask you to redo it. Aim for far
more than that.

### When it's done

It prints your movement box and saves it to `config/vr_frame.json`:

```
  Workspace bounds (VR delta from neutral):
    VR_X  [-0.4183, +0.3047] m
    ...
  Calibration complete!  Run without --calibrate to start control.
```

If you see `⚠ WARNING: two arm axes share the same VR axis`, or
`positive/negative measurements disagree on dominant axis`, your movements were
too similar to each other. Run it again and move more deliberately in one clean
direction at a time.

---

## Step 5 - Teleoperate

In the same second terminal:

```bash
python3 ik_control.py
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

```bash
python3 ik_control.py --side left --scale 0.5
```

That's one arm only, moving at half your hand's speed. Once you're comfortable,
run the plain `python3 ik_control.py` for both arms.

**Useful options:**

| Option | What it does |
|---|---|
| `--side left` | Control only the left arm (or `right`) |
| `--scale 0.7` | Arm moves 70% as far as your hand - use if it overshoots |
| `--max-delta 0.02` | Slower, smoother reactions (default 0.05 m per update) |
| `--with-orientation` | Feed your wrist rotation into the IK as well |

---

## Stopping

Press **Ctrl+C** in the second terminal first, then **Ctrl+C** in the Step 2
terminal.

> **Ctrl+C in the Step 2 terminal while it's still at the ENTER prompt does not
> clean up the arm bridges** - the shutdown handler isn't installed until after
> that prompt. The bridges keep running and hold the USB ports, so the next run
> fails with `could not open port`. Clear them with:
> ```bash
> pkill -f so101_bridge_
> ```
> Running this every time before you start is harmless and saves grief.

**The arms stay stiff after you stop** - the servos hold their last position.
Switch the arms off to relax them.

---

## Running it again later

Steps 1 and 4 are done forever. A normal session is:

```bash
# Terminal 1
pkill -f so101_bridge_                # clear anything left over
python3 setup_and_launch.py
#   -> "Run full setup?"  press Enter (N) to reuse your saved ports and IP
#   -> stop at the "press ENTER to start teleoperation" prompt

# Start the headset app  (Step 3c)

# Terminal 2
python3 ik_control.py
```

Answering `N` to "Run full setup?" is safe from the second run onwards - by then
`config/ports.json` holds *your* ports. It still asks about your IP, so press
Enter there too.

Only re-run the full setup if you plug the arms into different USB ports, or if
the ports got reassigned after a reboot.

---

## If something goes wrong

**`ModuleNotFoundError: No module named 'bus'`**
You're not in the `src` folder. `cd` into it.

**`[ik_control] ERROR — URDF not found`, or the teleop bridge dies loading a URDF**
`urdf/so101_follower.urdf` and `urdf/so101_follower_pybullet.urdf` should sit
next to `config/` and `src/`. Check with `ls ../urdf/`. If they're gone, the same
two files are checked in on the `windows_version` branch under
`terra_vr_windows/urdf/`.

**`serial.serialutil.SerialException: [Errno 13] Permission denied: '/dev/ttyACM0'`**
You're not in the `dialout` group, or you are but haven't logged out and back in
since. See Step 1b, then check with `groups | grep dialout`.

<a name="a-port-appears-then-disappears-a-few-seconds-later"></a>
**A port appears, then disappears a few seconds later**
`brltty` (the braille display daemon) claims USB serial devices on Ubuntu 22.04
and takes the port away from you. Confirm with `journalctl -b | grep -i brltty`,
then remove it:
```bash
sudo apt remove brltty
```
Unplug and replug the arms afterwards.

**`could not open port '/dev/ttyACM0'` or `Device or resource busy`**
An old bridge is still holding the port:
```bash
pkill -f so101_bridge_
```
If that doesn't do it, `sudo lsof /dev/ttyACM0` will show you what has it.

<a name="the-arms-dont-move-at-all-and-there-are-no-errors"></a>
**The arms don't move at all, and there are no errors**
No hand data is reaching the PC. Check, in order:
1. Does the Step 2 terminal show `[VR] HTS listener starting on 0.0.0.0:8000`?
   If it shows a different IP, see the next entry.
2. Is the headset app running and streaming?
3. Is the headset on the same Wi-Fi as the PC?
4. Did you type the right IP into the app? Re-check with `hostname -I`.
5. Is `ufw` active and blocking port 8000? (Step 3b.)

Run `python3 wrist_plot.py` in a third terminal - if it draws moving lines, the
hand data is fine and the problem is downstream.

**`[VR] HTS client error: ... Cannot assign requested address`**
`tcp_host` is set to an IP this PC doesn't have - usually because the address was
pinned once and the router has since handed out a different one. Answer `y` at
Question 4 and enter `0.0.0.0`, or edit `config/ports.json` and set
`"tcp_host": "0.0.0.0"`.

**The arms move but stop way too early**
Your movement box from Step 4 is too small. Re-run
`python3 ik_control.py --calibrate` and reach much further this time.

**`[ik_control] No calibration file — using default frame mapping`**
You skipped Step 4. The arms will still move, but along whichever axes the
built-in default guesses - probably not the ones you want, and with no workspace
limits. Run `python3 ik_control.py --calibrate`.

**The arms jitter, or two things seem to be fighting for control**
You pressed Enter at the Step 2 prompt *and* started `ik_control.py`. Both
controllers are now sending positions to the same arms. Kill one:
```bash
pkill -f teleop_bridge_node.py
```

**The arms move the wrong way**
Your movement box was recorded with confusing motions. Re-run Step 4, moving
clearly in one direction at a time.

**A joint slams into its end stop, or a servo gets hot**
Turn the arms off immediately. This means the arm calibration doesn't match your
hardware - you probably pressed Enter instead of typing `y` at
`Re-calibrate? [y/N]` in Step 2. Re-run Step 2 and type `y` this time.

**`lerobot-calibrate: command not found`, or a `FileNotFoundError` traceback from `setup_and_launch.py`**
Step 1e didn't finish, or you're in the wrong conda env. Run `conda activate lerobot`
then `pip install lerobot` again.

**lerobot refuses to install: `requires-python >=3.12`**
You're in the Python 3.10 env from `environment.yml`. Make the 3.12 env in
Step 1c.

**pybullet errors about a compiler, or `Python.h: No such file or directory`**
You pip-installed it without a toolchain. Fix it with:
```bash
pip uninstall pybullet -y
conda install -c conda-forge pybullet -y
```

**`ImportError: cannot import name 'convert_hand_frame_unity_left_to_right'`**
Your `hand-tracking-sdk` is too old:
```bash
pip install -U hand-tracking-sdk
```

**Matplotlib tools fail with a TkAgg / `no display name` error**
`wrist_plot.py`, `wrist_live.py` and `arm_viz.py` need Tk and a desktop session.
In a conda env: `conda install tk -y`. Over SSH, forward X11 (`ssh -X`) or skip
these tools - they're optional.

---

## Safety

- **Type `y` at both prompts in Step 2.** Skipping arm calibration is the main
  way this hardware gets damaged.
- **Reach far during Step 4.** The movement box is what keeps a sudden hand
  motion from flinging the arm.
- **Keep the table clear.** The arms follow your hands, not what's in the way.
- **Know how to stop:** Ctrl+C in both terminals, and keep the arms' power
  switch within reach.
- **Start with `--side left --scale 0.5`** on your first run.

---

## Extra tools (optional)

Run these from `src` while the Step 2 terminal is running.

| Command | What it does |
|---|---|
| `python3 check_torque.py --watch` | Live view of how hard each servo is working. Anything above 90% load means a servo is straining - stop and check. |
| `python3 zero_arms.py` | Move both arms back to their neutral position |
| `python3 wrist_plot.py` | Live graph of your hand tracking - the quickest way to confirm the headset is connected |
| `python3 wrist_live.py` | Wrist dashboard that also drives servos 4 and 5 directly, no IK |
| `python3 arm_viz.py` | Standalone 2-link arm animation, no hardware needed |
| `python3 test_so101.py --port /dev/ttyACM0 --cal ../config/left_arm.json` | Interactive menu to test one arm over USB with no VR involved |
| `python3 tcp_wireless_ros.py --host 0.0.0.0 --port 8000` | The VR listener on its own, if you want to run the pieces by hand |

> `test_so101.py` and `simple_test_so101.py` have the original author's absolute
> paths baked in as defaults (`/home/ubunt2/...`). Always pass `--cal` yourself,
> and edit the constants at the top of `simple_test_so101.py` before running it.

> **Stop the arm bridges first** before running `test_so101.py` - it opens the
> serial port directly and can't share it with a bridge.

---

## Appendix - the built-in 2-DOF teleop bridge

If you press Enter at the Step 2 prompt instead of stopping there,
`setup_and_launch.py` starts `teleop_bridge_node.py`. This is a **different,
simpler controller**:

| | `teleop_bridge_node.py` (press Enter) | `ik_control.py` (Steps 4-5) |
|---|---|---|
| Arm joints solved | 2 (shoulder_lift + elbow_flex), pan driven separately | 5, full PyBullet IK |
| Hand calibration | none needed | needs Step 4 |
| Reach | fixed, planar | your calibrated box |
| Wrist + gripper | yes | yes |

It needs no hand-movement calibration, so it's a quick way to confirm the arms
and headset are talking to each other. It's also less capable - the end effector
stays in a plane and the workspace isn't matched to your reach.

**Never run both at once.** They both publish positions to the same arm bridges
and the servos will judder between two sets of targets. To switch from this mode
to the full IK controller:

```bash
pkill -f teleop_bridge_node.py
python3 ik_control.py
```

---

## Appendix - older scripts you can ignore

`src/` also holds the earlier versions of these scripts, kept for reference:
`so101_bridge.py`, `fk_ik_2dof.py`, `fk_ik_2dof_dual.py`, `teleoperation.py`,
`teleop_bullet.py`, `wrist_servo.py`, `roll_servo4.py`, `yaw_servo5.py`,
`right_wrist_subscriber.py` and `wrist_live_copy.py` - plus `../CMakeLists.txt`
and `../launch/`, which belong to that older ROS 2 workflow.

**The 5 steps above don't use any of them.** If you're following this guide, work
only with the scripts named in it.

---

## How the pieces fit together

Useful when something is silent and you're trying to work out which process is
missing. All of these are localhost TCP, all JSON lines.

| Port | Carries | Written by | Read by |
|---|---|---|---|
| 8000 | Quest hand tracking (from the headset, over Wi-Fi) | Hand Tracking Streamer app | `setup_and_launch.py` / `tcp_wireless_ros.py` |
| 5555 | wrist poses, pinch distance, head pose | `setup_and_launch.py` | `ik_control.py`, `teleop_bridge_node.py`, `wrist_plot.py` |
| 5556 | left arm position commands | `ik_control.py`, `zero_arms.py` | `so101_bridge_left.py` |
| 5557 | right arm position commands | `ik_control.py`, `zero_arms.py` | `so101_bridge_right.py` |
| 5558 | left arm feedback (position, load, temperature) | `so101_bridge_left.py` | `check_torque.py` |
| 5559 | right arm feedback | `so101_bridge_right.py` | `check_torque.py` |

Check what's actually listening with:

```bash
ss -tlnp | grep -E '555[5-9]|8000'
```

---

## Questions?

Something not working, or want to suggest an improvement? Get in touch:

**\<Sarthak Jain>** - \<sarthak.jain@e-yantra.org>
**\<Sahil Shinde>** - \<sahil.shinde@e-yantra.org>

You can also open an issue on the GitHub repo.
