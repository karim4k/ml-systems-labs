# Data card: UCI Bank Marketing (lead scoring)

- **Source:** UCI Machine Learning Repository, "Bank Marketing" (Moro, Cortez and Rita, 2014), file `bank-full.csv` from `bank.zip`.
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the UCI dataset page (doi:10.24432/C5K306).
- **What a row is:** one client contacted in a phone marketing campaign of a Portuguese bank, May 2008 to November 2010.
- **Size:** <<rows>> rows, 16 input columns plus the target `y` (subscribed to a term deposit: yes/no). Positive rate <<rate>>.
- **Missing values:** coded as the category `unknown` (job, education, contact, poutcome), kept as its own category. `pdays = -1` means never contacted before (<<share>> of rows); a derived flag `contacted_before` is added.
- **Leakage:** `duration` (call length) is known only after the call, so it is removed before anything else.
- **Split:** stratified train / validation / test = 70 / 15 / 15, seed 42, done before any fitting. Duplicates removed from train only. Preprocessing (median impute, scaling, one-hot) fitted on train only. SHA256 of each split in `results/split_info.json`.
- **Sensitive attributes:** age and marital status. They are used as features in the baseline; a fairness check by age group is planned.
- **Limits:** one bank, one country, 2008 to 2010 (financial crisis period), so results may not transfer to other banks or years. Strong class imbalance.
- **Intended use:** ranking leads before a call (course project). Not for decisions about individual credit or eligibility.
