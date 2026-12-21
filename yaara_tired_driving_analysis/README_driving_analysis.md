## Conceptual Mapping & Fatigue Detection Approach

Our goal is to detect driver fatigue **early—before a critical incident or harm occurs**—so that an arousal-boosting intervention (adaptive music) can be triggered proactively.

### Using `PVT` Reaction Time as a Driving Proxy
In the **AdVitam `Exp4`** dataset, drivers completed two 30-minute conditionally automated driving scenarios (`City` and `Country`) in either an alert state (`label_sleep = 0`, >7 hours of sleep) or a mildly sleep-deprived state (`label_sleep = 1`, <6 hours of sleep). Because the vehicle remained in automated mode until a single emergency takeover request (a dog crossing the road at the end of each block), continuous manual lane deviations were not recorded during the drive.

Instead, we use the **Psychomotor Vigilance Task (`PVT`)** measurements collected every 5 minutes during the drive (`Preprocessed/PVT/`), where drivers pressed a steering-wheel button as soon as a red circle appeared on the screen. In our system model, we **theoretically map this reaction time (`RT`) as a proxy for real-world driving responsiveness**—representing how quickly a driver reacts to an unexpected cue during active driving, such as:
- Sudden brake lights from the vehicle ahead,
- A visual or auditory collision-warning alert (`ADAS`), or
- A minor road perturbation requiring a rapid steering or braking adjustment.

### Classification Logic
Rather than using the end-of-scenario emergency takeover (`TOR`) only to confirm fatigue after the fact, we invert the experimental direction: we treat the measured `PVT` reaction times (and, if extended, continuous physiological features from `ECG`/`EDA`/`RESP`) as **input signals (`X`)** to classify the driver's fatigue state (`y = label_sleep`) into actionable levels (e.g., **Alert**, **Warning / Early Slowdown**, and **Drowsy — trigger arousal intervention**). Thresholds are derived empirically from the reaction-time distribution of the alert group (e.g., percentiles or standard deviations above the alert baseline) and validated against standard `PVT` vigilance criteria.

### Limitation
Because the original stimulus in `Exp4` was a visual red circle on a simulator screen during automated monitoring rather than a complex manual driving maneuver, `PVT` reaction time serves as an **indirect cognitive-motor proxy** for real-world driving reaction time. Actual lane-keeping and braking reactions under manual driving may show different absolute latencies and variability.
