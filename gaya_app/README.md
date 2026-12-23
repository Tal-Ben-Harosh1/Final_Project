# Music tempo and long-distance driving

Python project based on Li, Chen & Zhang (2019), *Effect of Music Tempo on
Long-Distance Driving: Which Tempo Is the Most Effective at Reducing Fatigue?*
i-Perception 10(4). doi:10.1177/2041669519861982

## Files

| File | Purpose |
|---|---|
| `paper_data.py` | Data from the paper's Tables 2-5, classification functions, analysis helpers and sanity checks |
| `audio.py` | Generates a metronome WAV at a chosen BPM |
| `app.py` | Streamlit interface |
| `requirements.txt` | Python packages |

## Setup and run

```
pip install -r requirements.txt
streamlit run app.py
```

Run the sanity checks against the paper's claims:

```
python paper_data.py
```

## Notes and limitations

- The paper reports only means and standard deviations (16 drivers), so tests cannot be re-run.
- The original music recordings are not available; the interface plays a metronome at the same BPM, which reproduces tempo only.
- Table 3: the no-music horizontal and vertical visual-search values are an exact mirror of each other, which is suspicious.
- Data covers minutes 80-140 of the drive only.
- The 5-minute curves (`CURVES` in `paper_data.py`) were read from Figures 3-7 and are estimates (about +-1-2% of each axis range). They are validated by checking that the mean of each period's 5-minute values matches the paper's Table 2-3 means (max deviation: R 0.02; other metrics under 0.4).
