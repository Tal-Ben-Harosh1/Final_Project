# Final_Project
פרויקט סיום של קורס עיבוד נתונים בפייתון. נושא - איך לשפר עוררות בזמן נהיגה.

# Dataset & Scientific Source
## מאגר הנתונים (DROZY)
* מאגר הנתונים הגולמי (`DROZY/`) **אינו מועלה ל-GitHub** (בשל גודלו ובשל תנאי הרישיון של DROZY האוסרים הפצה מחדש).
* כל חברת צוות מורידה את המאגר בנפרד מאתר האוניברסיטה של ליאז' (ULg ORBi) וממקמת אותו בתיקייה `DROZY/` בשורש הפרויקט.
* התיקייה `DROZY/` נשמרת כ-**Read-Only** — הקוד קורא ממנה בלבד וכותב פלטים/פיצ'רים מעובדים לתיקיות נפרדות (`data/processed/`, `outputs/`).

### ציטוט חובה (לפי רישיון DROZY)
> Massoz, Q., Langohr, T., François, C., & Verly, J. G. (2016). *The ULg Multimodality Drowsiness Database (called DROZY) and Examples of Use*. Proceedings of the 2016 IEEE Winter Conference on Applications of Computer Vision (WACV 2016), Lake Placid, NY, March 7–10, 2016.

## "A dataset on the physiological state and behavior of drivers in conditionally automated driving"
השתמשנו במאמר זה על מנת לבסס את השימוש שלנו במדידת סטיות מהכביש והקשר שלהן לעייפות
This module uses data from the **AdVitam** driving simulator dataset, published as an open-access resource (CC BY 4.0) on Zenodo:

> Meteier, Q., Capallera, M., de Salis, E., Angelini, L., Carrino, S., Widmer, M., Abou Khaled, O., Mugellini, E., & Sonderegger, A. (2023). *A dataset on the physiological state and behavior of drivers in conditionally automated driving.* Data in Brief, 47, 109027. https://doi.org/10.1016/j.dib.2023.109027  
> **Repository:** https://doi.org/10.5281/zenodo.7319612 (Version 1.1)

### Subset Used: `Exp4` (Sleep Deprivation & Fatigue)
The full dataset comprises 346 drivers across six fixed-base driving simulator experiments (five conditionally automated L3-SAE and one manual L0-SAE). For this project, we only use **`Exp4`** (`Exp4.zip`), which specifically investigates driver fatigue induced by sleep deprivation across two driving environments (rural/countryside vs. urban) and two times of day (`10:00` and `16:00`).

### Key Variables & File Formats
- **Fatigue labels:** `label_sleep` (`0` = alert / not sleep-deprived, `1` = drowsy / sleep-deprived).
- **Driving behavior (`/Driving`, `.txt` files):** `SteeringWheelAngle` (degrees), vehicle coordinates (`Position X`, `Position Y`, `Position Z`), `VehicleSpeed` (km/h), `AcceleratorBrakePedalPos` (`-1` braking to `1` accelerating), and `Autonomous Mode (T/F)` indicating whether the driver has manual control.
- **Physiological signals (`/Physio`):** Raw ECG, electrodermal activity (EDA), and respiration (RESP) sampled at `1000 Hz`, alongside preprocessed `.csv` feature tables computed with `NeuroKit` in Python.
- **Documentation files:** Accompanying `README.md`, `Exp4_README.md`, and `physiological_indicators.xlsx` describe the folder layout, experimental protocol, and physiological column definitions.

### Limitations
Because `Exp4` simulates conditionally automated driving (L3-SAE) rather than continuous manual driving, segments with `Autonomous Mode = True` must be filtered out when analyzing manual lane-keeping and steering behavior. physiological monitoring is limited to ECG, EDA, and respiration.