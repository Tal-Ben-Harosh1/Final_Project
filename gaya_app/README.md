# Driver fatigue and music tempo

Python project based on Li, Chen & Zhang (2019), *Effect of Music Tempo on
Long-Distance Driving: Which Tempo Is the Most Effective at Reducing Fatigue?*
i-Perception 10(4). doi:10.1177/2041669519861982

The app reads the driver's fatigue result (Drozy JSON contract) and chooses the
music: tempo and action, using the data of the paper.

## Files (all next to `app.py`)

| File | Purpose |
|---|---|
| `app.py` | Driver app (Streamlit): fatigue result -> music decision |
| `pages/1_Paper_explorer.py` | Second page: the paper's data, charts and analysis |
| `fatigue_music.py` | Reads and validates the JSON files, decides the music |
| `paper_data.py` | Data from the paper's Tables 2-5 and Figures 3-7, classification, analysis, sanity checks |
| `audio.py` | Generates a metronome WAV at a chosen BPM |
| `sample_data/` | The Drozy example JSON files and the sample music output |
| `test_fatigue_music.py` | Tests for `fatigue_music.py` |
| `DOCUMENTATION.md` | Full description of the functions, data and analysis |
| `requirements.txt` | Python packages |

## Setup and run

```
pip install -r requirements.txt
streamlit run app.py
```

All files must be in the same folder as `app.py` (and the `pages` and `sample_data`
folders next to it), otherwise Python raises `ModuleNotFoundError`.

Checks:

```
python paper_data.py            # 71 sanity checks against the paper
python test_fatigue_music.py    # 21 tests for the JSON adapter
python fatigue_music.py sample_data/sample_app_output.json 125   # prints the recommendation JSON
```

## Notes and limitations

- The fatigue level comes from a camera-based model; the paper measured fatigue with EEG. The level names match, the measurements do not.
- The paper reports only means and standard deviations (16 drivers), so tests cannot be re-run.
- 5-minute curves in `paper_data.py` were read from Figures 3-7 and are estimates.
- The original music recordings are not available; the app plays a metronome at the same BPM (tempo only).
- Data covers minutes 80-140 of the drive only.
- The safety rules (suggest a break, stop when asleep) are our design, not from the paper.
