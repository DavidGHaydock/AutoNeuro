# Step-by-step Set-up

Here, we will give a detailed guide for our specific hardware set-up. Whilst we cannot assist you with the specifics of your own set-up, we hope that our set-up acts as a sufficient guide for yours. If you do not have a scanner to hand, the simulated scanner (see [Running AutoNeuro](./Running-AutoNeuro.md)) gives you the same pipeline with no hardware at all.

The throughput for our set-up is as follows:

* Images are **reconstructed on the scanner** (CMRR MB‑EPI; Siemens 3T Prisma).
* Scanner exports images via **FIRE** (Fast Image Reconstruction Export) in **ISMRMRD image** format.
* **Gadgetron** on `intermediate-pc` accepts FIRE and **forwards** (no processing) to the analysis machine.
* The `stimulus-pc` runs a Python listener using the `gadgetron` library (AutoNeuro), which yields slice arrays as NumPy and assembles 3D volumes for processing.

---

## 0) Prerequisites and roles

**Machines & roles**

* **Scanner (Siemens 3 T, syngo MR E11/XA)**: Runs the scan + on‑scanner recon. Sends FIRE to the Gadgetron host.
* **Gadgetron host (`intermediate-pc`)**: Receives ISMRMRD *images* on port **9002**, relays to analysis machine.
* **Analysis machine (`stimulus-pc`)**: Listens for relayed ISMRMRD images; runs your Python pipeline.

**Accounts & permissions**

* Scanner user with access to **Research Mode** and protocol editing.
* sudo/admin on `intermediate-pc` to install/run Gadgetron and open firewall ports.

**Networking**

* Static IPs recommended. Example:

  * Scanner: `10.0.0.10`
  * Gadgetron host (`intermediate-pc`): `10.0.0.20`
  * AutoNeuro host (`stimulus-pc`): `10.0.0.30`

* Open/connectivity:

  * **Scanner → intermediate-pc:9002/tcp** (Gadgetron listening port)
  * **intermediate-pc → stimulus-pc:18000/tcp** (relay destination; choose any free port, 18000 is an example)

**Software**

* **Gadgetron** (on `intermediate-pc`) via **Conda** or **Docker** (see [here](https://gadgetron.readthedocs.io/en/latest/obtaining.html)).
* **Python** (on `stimulus-pc`) - with AutoNeuro installed (see the README [here](https://github.com/DavidGHaydock/AutoNeuro) for our installation guide).

---

## 1) Prepare the Gadgetron host (`intermediate-pc`)

You can run Gadgetron either with Conda or with Docker. If you choose to use Gadgetron, we recommend you follow their installation guide [here](https://gadgetron.readthedocs.io/en/latest/obtaining.html).

### Firewall & reachability

```bash
# On `intermediate-pc` (Ubuntu examples)
sudo ufw allow 9002/tcp        # incoming from scanner
sudo ufw allow 18000/tcp        # outgoing relay target on analysis machine
```

---

## 2) Create the Gadgetron relay configuration

Create `/opt/gadgetron/config/autoneuro.xml` on `intermediate-pc`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <version>2</version>

    <readers>
        <reader>
            <slot>1022</slot>
            <dll>gadgetron_mricore</dll>
            <classname>MRIImageReader</classname>
        </reader>
    </readers>

    <writers>
        <writer>
            <slot>1022</slot>
            <dll>gadgetron_mricore</dll>
            <classname>MRIImageWriter</classname>
        </writer>
    </writers>

    <stream>
        <external>
            <!-- Analysis machine (stimulus-pc) -->
            <connect address="10.0.0.30" port="18000"/>
        </external>
    </stream>
</configuration>
```

* **Slot 1022** = ISMRMRD **image** messages.
* The `<stream><external><connect …/>` stanza makes Gadgetron **forward** images to your analysis machine (`stimulus-pc`).

Restart Gadgetron (or start it if not running) and watch for the "Running on port 9002" line.

---

## 3) Configure the scanner

### Scanner Protocol

Since we use a Siemens Prisma 3T, we utilise FIRE, which is [an on-scanner image reconstruction add-in for Siemens scanner configurations](https://cds.ismrm.org/protected/21MProceedings/PDFfiles/2089.html). We use the [CMRR multiband EPI protocol](https://www.cmrr.umn.edu/multiband) as it interacts seamlessly with the image reconstruction framework. You do not necessarily need to use this framework. Any sequence that performs reconstruction on-scanner, and exposes ICE image objects will work.

### Image Reconstruction

On the (Siemens) scanner console:

1. Open your protocol.
2. Go to the **Inline / ICE / Add‑ins** section.
3. Click **Add…** and choose **Generic Gadgetron / External Reconstruction / FIRE** (label varies by software version).
4. Set the parameters:

   * **Host**: `10.0.0.20` (IP of `intermediate-pc`)
   * **Port**: `9002` (Gadgetron listen port)
   * **Transfer mode**: **Image** (not Raw)
   * **Config name**: `autoneuro.xml` (must match the file on `intermediate-pc`)
   * Leave other fields at default (timeout, retries) unless your site policies require changes.
5. Save the protocol.

When you run the scan, the on‑scanner reconstruction publishes each image to FIRE, which connects to `intermediate-pc:9002`, loads `autoneuro.xml`, and streams images to the `stimulus-pc`.

---

## 4) Prepare the analysis machine `stimulus-pc`

### Python environment

First, Python 3.10 or newer is required for AutoNeuro to run (the README targets Python 3.10; our own development environment runs it under Python 3.12 in a pinned virtual environment). Ensure it is installed on the `stimulus-pc`.

Next, download AutoNeuro, by `cd`-ing to your desired folder in the terminal and then running the command:

```
git clone https://github.com/DavidGHaydock/AutoNeuro.git
```

(This repository continues the original AutoNeuro project, first released as Mimbero/AutoNeuro.)

Following download, navigate to the root of the project folder (`cd /path/to/install/AutoNeuro`) and create a virtual environment for AutoNeuro to run inside:

```
python3 -m venv .venv
```
Activate the environment:
```
source .venv/bin/activate
```
and install dependencies from the requirements file in AutoNeuro:
```
pip install -r requirements.txt
```

AutoNeuro is now set-up to run on the PC. From the project root, navigate to `autoNeuro/core/config.py` and ensure that the variable `port_number` is set to the same port you chose in the Gadgetron config (above example used 18000). These settings can also be overridden per run in the `modality` section of a run config in `configs/`.

Also ensure that these variables in `core/config.py` match your settings on the scanner:
1. tr_in_seconds - Duration taken to capture whole volume, needed to ensure timings are captured correctly.
2. n_dummy_seconds - number of initial volumes to ignore whilst B0 normalises.
3. image_dimensions - needed so AutoNeuro knows how many slices to wait for and to check the slices received are the right size.

### How AutoNeuro listens for images

* When you run AutoNeuro - either with `python run_experiment.py` from root or by running `run_experiment.py` in your IDE of choice, the program:
1. opens a **TCP listener** on `stimulus-pc` (via the Gadgetron wrapper in `autoNeuro/processing/acquisition.py`; see the online volume generator there).
2. Decodes incoming **ISMRMRD image messages**.
3. Yields each **slice** as a NumPy array via `item.data` for your handler to stack into 3D volumes.

---

## 5) End‑to‑end test procedure

1. **Start Gadgetron** on `intermediate-pc` and confirm it prints "Running on port 9002" (or whatever port you set it to).
2. **Start your Python analysis app** on the stimulus machine (listening on **18000**).
3. **Run a short scan** (localiser or 5‑10 s EPI) using the FIRE‑enabled protocol.
4. **Observe logs**:

   * `intermediate-pc` logs show a connection from the scanner and loading of `autoneuro.xml`.
   * AutoNeuro will give logs that show when the whole volume received (`[DAQ] Volume … arrived from scanner …` messages).

5. Confirm that your processing loop receives a first "dummy" ACK or a processed volumes and ignores them.

---

## 6) Troubleshooting

**Scanner can't connect to `intermediate-pc`**

* Gadgetron not running or firewall blocked. Start `gadgetron`; `sudo ufw allow 9002/tcp`.
* Wrong IP/port in the protocol add‑in.

**Gadgetron connects but AutoNeuro receives nothing**

* `<connect address/port>` in XML is wrong.
* `stimulus-pc` listener not running or blocked by firewall.
* Test with `nc -l 18000` on `stimulus-pc` and re‑run a short scan.

**Image size or slice ordering issues**

* Ensure `image_dimensions` on config.py matches the protocol (Nx, Ny, Nz).

**Latency too high**

* Prefer wired gigabit for all links.
* Avoid Wi‑Fi on the analysis machine.
* Keep Gadgetron XML minimal (no extra gadgets), as shown.

**Config name mismatch**

* Scanner sends `autoneuro.xml`. That file **must exist** in Gadgetron's config path on `intermediate-pc`.

---

## 7) Our Own Operational notes

* **Reconstruction site**: All recon is **on the scanner**; Gadgetron only relays images.
* **Formats**: Scanner DB stores DICOMs as usual. FIRE exports **ISMRMRD images** for real‑time.
* **Ports**: Default Gadgetron listen is **9002**; use any free port (e.g., **18000**) between `intermediate-pc` and `stimulus-pc`.
* **Logging**: Check the `results/` folder of AutoNeuro (`results/results_YYYYMMDD_HHMMSS/`) for more exhaustive logs.
* **Security**: Keep these ports on a private VLAN and restrict firewall rules to known IPs.

---

## 8) (Optional) Verifying scanner‑side reconstruction parameters

If you need to document what *on‑scanner* reconstruction did (e.g., GRAPPA factor, Partial Fourier):

* Use `dcmdump` on a DICOM from the scanner database:

```bash
dcmdump file.dcm | grep -E "Reconstruction|Fourier|Parallel|Algorithm|Coil|ImageType|Sequence"
```

* For Siemens private CSA headers (more detail):

```bash
dcmdump +P 0029,1010 +P 0029,1020 file.dcm
strings file.dcm | grep -E "GRAPPA|PAT|Fourier|ICE|Coil|SMS"
```

These confirm what the scanner applied during reconstruction. (FIRE forwards the **already‑reconstructed** images.)

---

## 9) Quick checklist (hand‑off)

* [ ] Gadgetron installed and **running** on `intermediate-pc`; port **9002** open.
* [ ] `autoneuro.xml` present on `intermediate-pc` with `<connect address="stimulus-pc-IP" port="18000"/>`.
* [ ] Scanner protocol includes **FIRE/Gadgetron add‑in**: Host=`intermediate-pc`, Port=`9002`, Mode=`Image`, Config=`autoneuro.xml`.
* [ ] AutoNeuro listener running on **18000**.
* [ ] Short scan confirms end‑to‑end streaming and volume assembly.

---

# Summary
```
+-------------------------------------------------------------+
|                       fMRI Scanner                          |
|-------------------------------------------------------------|
| - Acquires EPI raw data per slice                           |
| - Reconstructs Images using FIRE                            |
| - Destination: Gadgetron PC at your specified port          |
+-------------------------------------------------------------+
                              │
                              │   Ethernet (TCP/IP)
                              ▼
+-------------------------------------------------------------+
|                   Intermediate Gadgetron PC                 |
|-------------------------------------------------------------|
| - Runs Gadgetron server (listens on port sent to by scanner)|
| - Streams reconstructed slices to AutoNeuro PC              |
+-------------------------------------------------------------+
                              │
                              │   Ethernet (TCP/IP)
                              ▼
+-------------------------------------------------------------+
|                      AutoNeuro Stimulus PC                  |
|-------------------------------------------------------------|
| - Receives reconstructed slices                             |
| - Converts input ISMRMRD images into numpy arrays           |
| - Runs real-time preprocessing and analysis                 |
| - Drives stimulus presentation                              |
| - Provides adaptive feedback to participant                  |
+-------------------------------------------------------------+
```

In the end, you can design the specifics of the throughput however you want, so long as the slices come into AutoNeuro one at a time, in a format that it can read. If you don't use Gadgetron, you will have to edit the online acquisition path in `autoNeuro/processing/acquisition.py` (the `DataAcquisition` class and its online volume generator) so that it utilises your own conversion pipeline rather than Gadgetron's wrapper.
