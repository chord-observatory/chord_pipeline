<h1 align="center">CHORD Analysis Pipeline</h1>


This is the repository for the CHORD analysis pipeline. 

Development follows the [CHORD pipeline guidelines](https://github.com/chord-observatory/Pipeline),
which describe the workflow, reviews, coding rules, testing and releases for
all CHORD analysis software. Please read them before contributing.

Important notes:

 - *Don't* develop directly in `main`, use a feature branch for any change, and merge back into *main* promptly. Merging should be done by filing a Pull Request.

## Installation

1. Prerequisites: `python3`, `pip`, `virtualenv`, and Rust (`cargo`) to build
   wyvern. On Fir, load the modules first:

    ```sh
    module use /project/rrg-kmsmith/shared/chord_env/modules/modulefiles
    module load chord/python/2025.05 rust
    ```

2. From the repository root, create and populate the environment (the
   dependencies are cloned into `venv/src`):

    ```sh
    bash mkvenv.sh
    ```

   - For a clean environment that ignores system packages, add `-i`.
   - On the site computers, use `-s` to install from
     `requirements_site_computers.txt`.
   - The default install is `pip install -e .`; for the old
     `setup.py develop` flow add `-l`.
   - `bash mkvenv.sh -h` lists the other options (`-v` environment path, `-n`
     prompt name, `-e` source path).
3. Activate the environment:

    ```sh
    source venv/bin/activate
    ```

4. Check that it works:

    ```sh
    python -c "import chord_pipeline; print(chord_pipeline.__version__)"
    ```

## Structure
Tasks should go into the appropriate subdirectory of `chord_pipeline/`.

- `chord_pipeline/core/`: the basic building blocks
  - `container.py`: containers for CHORD data products.
  - `dataquery.py`: tasks to find the data of a night (`QueryAcquisitions`) and to
    describe its inputs and choose the ones to use (`QueryInputs`, from the
    real-time input flags of the data and the feed mask history of chord_util).
  - `io.py`: tasks to load data (`LoadCorrDataFiles`).
  - `telescope.py`: telescope models of the CHORD array; `CHORDPathfinder` made from
    the data of a night by `TelescopeFromData`
- `chord_pipeline/analysis/`: tasks operating on data.
  - `calibration.py`: eigen-calibration with a point source transit
    (eigendecomposition, response, transit fit, gains, flagging and
    interpolation).
- `chord_pipeline/processing/`: tools to run the pipeline in production
- `chord_pipeline/synthesis/`: tasks for simulating data

New tasks go into the most closely matching module; ask if it isn't clear.
Code that is not specific to the pipeline belongs in chord_util, and code that
is not specific to CHORD belongs upstream in caput, draco or driftscan.

## Example: loading X-engine data

This pipeline configuration concatenates all the files of an acquisition into
a single timestream, distributed over frequency, and saves it:

```yaml
pipeline:
  tasks:
    - type: chord_pipeline.core.dataquery.QueryAcquisitions
      out: filelist
      params:
        acquisition: acq_20260911_232919_986789057

    - type: chord_pipeline.core.io.LoadCorrDataFiles
      requires: filelist
      out: tstream
      params:
        exclude_datasets: [eval, evec, erms]
        save: true
        output_name: "tstream_{tag}.h5"

    # Optionally, keep only the dish inputs
    - type: chord_pipeline.analysis.inputs.RemoveRFIMonitors
      in: tstream
      params:
        save: true
        output_name: "tstream_dish_{tag}.h5"
```

The acquisitions are looked for in `data_root`, else in `$CHORD_DATA_ROOT`, else in
the first existing directory of `dataquery.DEFAULT_DATA_ROOTS`:
`/project/rrg-kmsmith/chord-data/kotekan_vis_files/subset` on Fir, and
`/mnt/cs00/data/kotekan_vis_files/subset` at the compute site. So nothing needs to be
set on either machine; use `data_root` or `CHORD_DATA_ROOT` for another location.

Run it with `mpirun -np <N> caput-pipeline run config.yaml`. A full-band,
48-input timestream needs ~32 GB of memory per hour of data; use
`channel_range`, `input_type: dish` or `files_per_container` to reduce it.

## Example: the inputs and the telescope of a night

The inputs to use and the telescope come from the data, not from lists in the
configuration:

```yaml
    - type: chord_pipeline.core.dataquery.QueryInputs
      in: tstream
      out: inputmap
      params:
        save: true
        output_name: "inputmap_{tag}.h5"

    - type: chord_pipeline.core.telescope.TelescopeFromData
      in: [tstream, inputmap]
      out: tel

    - type: chord_pipeline.analysis.inputs.SelectGoodInputs
      in: [tstream, inputmap]
      out: tstream_good
```

Tasks that need the telescope take it with `requires: tel`. An input is used when
the real-time pipeline flagged it for at most half the time (`rt_threshold`) and
the feed mask history (`chord_util/data/pathfinder_feedmask.yaml`, or
`feedmask_file`) does not list it as bad; an entry can also list `good_inputs`,
real-time false positives to keep. The input map says why each input is not
used.

## Tests

The tests use small synthetic X-engine files from `tests/xengine_testdata.py`,
so no real data is needed. With the environment activated:

```sh
python -m pytest                # serial
mpirun -np 3 python -m pytest   # the same tests under MPI
```

`tests/test_pathfinder_data.py` also checks the loader against real pathfinder
X-engine data. It runs only where the data is readable (on the cluster, with
rrg-kmsmith access; a few GB of memory, a few minutes) and is skipped
elsewhere. Point it at other data with `CHORD_XENGINE_DATA` (directory of
acquisitions) and `CHORD_XENGINE_ACQ` (acquisition name).

## Development and Coding Standards

Code should adhere to the [CHORD contribution guidelines](https://github.com/chord-observatory/Pipeline/blob/main/CONTRIBUTING.md).
If you haven't looked at it please do so.

Also check the  [CHORD pipeline guidelines](https://github.com/chord-observatory/Pipeline). 

The main points are:

- **Branches.** Work in a short-lived feature branch named with your initials
  (e.g. `ab/short-description`) off `main`, and merge it back through a pull
  request once it is finished and tested. Don't commit to `main` directly, and
  don't keep long-lived personal branches.
- **Pull requests** need passing checks and an approval from a code owner, and
  are squash-merged. Their titles follow the conventional commit format (e.g.
  `feat(io): add LoadCorrDataFiles`), as they become the release notes.
- **Code** is formatted with `ruff format`, kept clean with `ruff check`, and
  documented with NumPy style docstrings; every change comes with tests.
- **Dependencies** are listed in `requirements.txt` (and
  `requirements_site_computers.txt`). Use `https` for public repositories and
  `ssh` only for private ones. Processing runs used for science should use
  released versions or exact commits, recorded with `save_versions` in the
  pipeline configuration.
- **Reproducibility.** The aim is that the input data together with this
  repository (and the recorded versions of its dependencies) always gives the
  same output.
