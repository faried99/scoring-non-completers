# Code for "How Non-Completers Are Scored Can Change Conclusions from Randomized Tutoring Experiments"

No student data are included, and the terms of the data do not allow redistribution. Download the files from https://osf.io/59shv/ and keep `processed_experiment_data.csv` and `59shv-osfstorage-archive.zip` in one folder. Some scripts also need `experiment_dataset_2021-09-23.zip`, which is inside that archive.

## score_check: test a scoring rule

Needs Python 3.9+, numpy, pandas (pytest for the tests).

    cd score_check
    python example.py
    python score_check.py example.csv --problems problems --compare mastery10
    python -m pytest

`example.py` writes simulated students, so it runs without any download. For your own file, name the columns:

    python score_check.py data.csv --condition support --score score --finished done --experiment exp --cluster class --problems n_problems

The tool splits the effect into a part from who stops and a part from scores, and warns when non-completers score above finishers. It also warns when their scores differ and `--problems` is missing, because the split can then hide the part from when they stopped. With `--compare`, it also estimates the effect under a second score and the difference between the two effects, with its interval. The tool does not choose the estimand: that depends on the question of the experiment. To test scoring code, pass a function to `check_rule`, as in `example.py`.

## analysis: results in the paper

Also needs scipy and statsmodels, and matplotlib for the figures. The results were produced with Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, statsmodels 0.15.0, and matplotlib 3.11.2. Comments are in Indonesian; the first lines of each script show how to run it.

| Script | Results |
|---|---|
| uji_ketahanan.py, angka_deskriptif.py | Audit of the released score (4.1) |
| banding_aturan_skor.py | Tables 5 and 6, Figure 1, Appendices A.1 and A.2 |
| galat_kelas_dan_keseimbangan.py | Table 2, completion in Table 8, class-level intervals for censoring |
| beda_antaraturan.py | Tables 7 and B1, leave-one-out results, early stopping |
| uji_asumsi_survival.py | Tables 8 and B3 |
| odds_ke_hazard.py | Note of Table B4 |
| dekomposisi_dan_posttest.py | Split of the effect (4.3, Table 9), Tables 10 and D1 |
| simulasi_aturan_skor.py | Figure 3 |
| simulasi_kepekaan.py | Table C2, extra leaving by first answer (4.4) |
| kepekaan_batas_dan_eksperimen.py | Split under other limits and share of finishers (4.3), differences between experiments (4.2), estimates for each pooled experiment (Table A5), mastery and persistence (4.2) |
| peta_bias.py | Figure 4 |
| simulasi_kelas.py | Simulation with students in classes, formula (3) in single data sets (4.4, Tables C3 and C4) |
| selisih_cox_heterogenitas.py | All 42 differences (Table A3), competing risks and the 389 students (4.3, Table B4), I² and prediction interval (4.2), missing prior knowledge (Appendix B.1) |
| waktu_dan_semua_perbandingan.py | Nine rules for all 15 comparisons (4.2, Table A4) and stopping by active time (4.3, Table B5); takes about 10 minutes with 4 processes |
| pemeriksaan_lanjutan.py | Constants of the released score and audit with errors clustered by class (4.1), Benjamini-Yekutieli correction (4.2), logistic models (3.4), problems outside both conditions in adaptive assignments (4.2), shortened gaps (4.3), direction of the difference in reaching the posttest (4.5, Table D1) |
| simulasi_kemiringan.py | Simulation with the slope of early stopping and the leaving at problem 10 of the real data (4.4, 5.1, Appendix C.2) |
| gambar.py | Draws Figures 1 to 4 from the files in `results`; needs no student data |
| pemeriksaan_tambahan.py | Repeated students and class sizes (3.4, 4.2, Appendix B.1), pooled intervals in Table 5, interval for the 61% (printed), Lee bounds (Tables 10 and D1), formula (3) with an unrecorded trait or leaving after wrong answers (4.4, Appendix C.2) |
| tuntas_dan_cox.py, cox_gabungan_5000.py | Completion against runs of correct answers in the logs (3.1, 4.2), Cox errors with repeated students (4.2) |
| posttest_dan_gambar2.py | Repeated students in the posttest experiments (4.5), intervals in Figure 2 |
| jawaban_pertama_dan_bobot.py | Early stopping by type of first response (4.3), censoring weights with earlier completion (Table B3), video vs text by stage (4.3), text score above 1 (Table 3), audit by outcome (4.1) |
| uraian_kemampuan_awal.py | Split of the effect within thirds of prior knowledge (4.3, Table B2), allocation and weight of each pooled experiment (Table A5), problems outside the condition in adaptive assignments (4.2) |
| rekonstruksi_dan_mekanisme.py | Reconstruction error of the released score (4.1), early stopping and the difference between rules in each experiment of both corpora (4.6; also needs ThisOne.csv), simulation in which support lowers stopping (4.4) |

`results` holds the output files, which contain group-level numbers only. The simulated students are not stored, because the scripts generate them again from fixed seeds.

## analysis_2016: planned test on earlier experiments (4.6)

Download `ThisOne.csv` from https://sites.google.com/site/las2016data/data/thison. The page states no license, so the file is not included. The plan and the code were written before outcomes were compared between conditions, but they were not registered. The comments and messages of the code were edited afterward; the analysis was not changed.

| Script | Results |
|---|---|
| uji_ulang_selent.py ThisOne.csv out --unblind | Table 11, Tables D2 and D3, nine rules in each experiment |
| daya_uji.py ThisOne.csv out.csv | Power (3.7) |
| eksploratif_rata_rata.py ThisOne.csv out.csv | Exploratory test of the mean, written after the results |
| empat_eksperimen.py ThisOne.csv out.csv | Smallest problem count and problems seen by finishers in each experiment (3.7, 4.6), written after the results |

The output is in `results_2016`.

## License

The code is under the MIT License (see `LICENSE`). The license does not cover the student data, which keep the terms of their own sources, or the paper.
