# B210 jammer

Generates a waveform (Gaussian/uniform noise, CW tone, sine, swept sine, two-tone) and transmits it via `python3-uhd`, in `jam_waveform.py`. jam_waveform.py custom script generates the different types of jammer.

## Steps

1. Build the image (only needed once, and again if `Dockerfile`,
   `entrypoint.sh`, or `jam_waveform.py` change):

   ```bash
   ./build.sh
   ```

2. Edit `config.env`:
   - `USRP_ARGS` --  `type=b200`, or pin an exact device with `serial=<serial>` if more than one USRP is attached (`uhd_find_devices`).
   - `FREQ`, `SAMP_RATE`, `GAIN`, `AMPLITUDE` -- the RF parameters for your test.
   - `WAVEFORM` -- `gaussian`, `uniform`, `const`, `sine`, `sweep`, or `2tone`.
   - `ON_SECONDS` / `OFF_SECONDS` -- leave both `0` for continuous jamming, or set both to alternate ON/OFF.
3. Run Jamming 

   ```bash
   ./run.sh
   ```

Stop with `Ctrl-C`.

## Notes

- `uhd_images_downloader` runs at image build time, so the container doesn't need internet access at run time to fetch the B210's FPGA/firmware images.
- `SAMP_RATE` doubles as the occupied jamming bandwidth for the noise waveforms (`gaussian`/`uniform`) -- they fill the entire sample rate, there
  is no separate bandwidth-shaping filter.
- The duty cycle uses real wall-clock `sleep`, not a sample counter, so `ON_SECONDS`/`OFF_SECONDS` are accurate regardless of CPU load.
- `jam_waveform.py` pre-generates `BUFFER_SECONDS` (default `1.0`) worth of samples once and loops it, rather than regenerating noise continuously -- needed to sustain high sample rates without underruns. It means the noise pattern technically repeats every `BUFFER_SECONDS`; raise it in `config.env` if that periodicity matters.
