"""WP1: the cohort loader on a tiny synthetic cBioPortal study, and the folds."""
import numpy as np
import pandas as pd
import pytest

from smhn.data import load_tcga_luad, read_case_list
from smhn.folds import combined_labels, repeated_folds


def _write(path, df, comment_lines=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for _ in range(comment_lines):
            fh.write("#comment\n")
        df.to_csv(fh, sep="\t", index=False)


@pytest.fixture
def study(tmp_path):
    ids = [f"P{i}" for i in range(6)]
    samples = [f"{p}-01" for p in ids]
    _write(tmp_path / "data_clinical_patient.txt", pd.DataFrame({
        "PATIENT_ID": ids, "AGE": [60, 70, 55, 80, 65, np.nan], "SEX": ["Male", "Female"] * 3,
        "AJCC_PATHOLOGIC_TUMOR_STAGE": ["STAGE IA", "STAGE IIB", "STAGE IIIA", "STAGE IV", "STAGE I", "STAGE II"],
        "PRIOR_DX": ["No", "No", "Yes", "No", "No", "No"], "HISTORY_NEOADJUVANT_TRTYN": ["No"] * 6,
        "IN_PANCANPATHWAYS_FREEZE": ["Yes"] * 5 + ["No"],
        "OS_MONTHS": [12.0, 24.0, 6.0, 0.0, 36.0, 10.0],
        "OS_STATUS": ["1:DECEASED", "0:LIVING", "1:DECEASED", "1:DECEASED", "0:LIVING", "0:LIVING"]}))
    _write(tmp_path / "data_clinical_sample.txt", pd.DataFrame({
        "PATIENT_ID": ids, "SAMPLE_ID": samples, "SAMPLE_TYPE": ["Primary"] * 6}))
    _write(tmp_path / "data_mutations.txt", pd.DataFrame({
        "Hugo_Symbol": ["TP53", "TP53", "KRAS", "KRAS"], "Tumor_Sample_Barcode": ["P0-01", "P1-01", "P1-01", "P4-01"],
        "Variant_Classification": ["Missense_Mutation", "Silent", "Missense_Mutation", "Nonsense_Mutation"]}), 0)
    cna = pd.DataFrame({"Hugo_Symbol": ["CDKN2A", "MYC"], "Entrez_Gene_Id": [1029, 4609]})
    for s, a, b in zip(samples, [-2, 0, -1, 0, -2, 0], [0, 2, 0, 1, 2, 0]):
        cna[s] = [a, b]
    _write(tmp_path / "data_cna.txt", cna, 0)
    for name in ("cases_sequenced", "cases_cna"):
        p = tmp_path / "case_lists" / f"{name}.txt"
        p.parent.mkdir(exist_ok=True)
        p.write_text("cancer_study_identifier: x\ncase_list_ids: " + "\t".join(samples) + "\n")
    return tmp_path


def test_luad_loader_flow_and_events(study):
    c = load_tcga_luad(study, genes_mut=["TP53", "KRAS"], genes_amp=["MYC"], genes_del=["CDKN2A"])
    assert [k for _, k in c.flow] == [6, 5, 4, 4, 3, 3, 3]      # freeze, OS > 0, neoadjuvant, prior dx, ...
    assert list(c.patients.index) == ["P0", "P1", "P4"]
    ev = c.events
    assert ev.loc["P0", "TP53_mut"] == 1 and ev.loc["P1", "TP53_mut"] == 0        # silent mutation ignored
    assert ev.loc["P4", "KRAS_mut"] == 1 and ev.loc["P1", "MYC_amp"] == 1 and ev.loc["P4", "CDKN2A_del"] == 1
    assert np.allclose(c.patients.time, [1.0, 2.0, 3.0]) and list(c.patients.event) == [1, 0, 0]
    d = c.to_survival_data(["TP53_mut", "KRAS_mut"], ["age10", "male"], "stage_group", ["I", "II", "III", "IV"])
    assert d.N == 3 and d.n == 2 and d.p == 2 and list(d.stratum) == [0, 1, 0]


def test_case_list_reader(study):
    assert read_case_list(study / "case_lists" / "cases_cna.txt") == {f"P{i}-01" for i in range(6)}


def test_repeated_folds_partition_and_balance():
    rng = np.random.default_rng(0)
    ev = rng.integers(0, 2, 103)
    st = rng.integers(0, 4, 103)
    folds = repeated_folds(combined_labels(ev, st), n_folds=5, n_repeats=3, seed=1)
    assert len(folds) == 15
    for r in range(3):
        tests = np.concatenate([te for rr, _, _, te in folds if rr == r])
        assert np.array_equal(np.sort(tests), np.arange(103))
    sizes = [len(te) for _, _, _, te in folds]
    assert max(sizes) - min(sizes) <= 2
    assert repeated_folds(ev, 5, 1, seed=1)[0][3].tolist() == repeated_folds(ev, 5, 1, seed=1)[0][3].tolist()
