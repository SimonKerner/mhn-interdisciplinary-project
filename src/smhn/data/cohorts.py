"""The two IDP cohorts: TCGA-LUAD (PanCancer Atlas; survival from TCGA-CDR, Liu et al. 2018) and
METABRIC ER+ (Curtis et al. 2012; Pereira et al. 2016), both from cBioPortal.

``load_cohort`` applies the exclusions of the analysis plan, records a flow chart (patients left after
every step), builds candidate genomic events (non-synonymous mutation, amplification = GISTIC +2,
deep deletion = GISTIC -2) for the genes in a candidate list, and keeps only patients profiled for
both mutations and copy number. Choosing the final ~10 events, covariates and strata is gate G1 of the
plan; ``configs/cohorts.toml`` holds the proposed values.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .cbioportal import read_case_list, read_table

NONSYNONYMOUS = {
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "In_Frame_Del",
    "In_Frame_Ins", "Splice_Site", "Nonstop_Mutation", "Translation_Start_Site",
}
STAGE_LEVELS = ("I", "II", "III", "IV")
NPI_LEVELS = ("good", "moderate", "poor")


@dataclass
class Cohort:
    name: str
    study: str
    endpoint: str
    patients: pd.DataFrame            # index PATIENT_ID: SAMPLE_ID, time (years), event, covariates, strata
    events: pd.DataFrame              # index PATIENT_ID: 0/1 candidate events (GENE_mut, GENE_amp, GENE_del)
    flow: list = field(default_factory=list)

    def event_frequencies(self) -> pd.Series:
        return self.events.mean().sort_values(ascending=False)

    def select_events(self, min_freq: float = 0.05, max_events: int = 10, include=()) -> list:
        """Most frequent candidate events with frequency >= min_freq (at most max_events), plus ``include``."""
        f = self.event_frequencies()
        chosen = list(include)
        for e in f.index:
            if len(chosen) >= max_events:
                break
            if f[e] >= min_freq and e not in chosen:
                chosen.append(e)
        return chosen

    def to_survival_data(self, events, covariates=(), stratum: str | None = None, levels=None):
        """SurvivalData for the chosen events, covariates and stratum column (levels in the given order)."""
        from ..survival import SurvivalData

        d = self.patients
        X = self.events.loc[d.index, list(events)].to_numpy(dtype=np.int8)
        Z = d[list(covariates)].to_numpy(dtype=float) if covariates else None
        s = None
        if stratum is not None:
            lev = list(levels) if levels is not None else sorted(d[stratum].dropna().unique())
            if d[stratum].isna().any() or not d[stratum].isin(lev).all():
                raise ValueError(f"stratum column {stratum!r} has missing or unknown levels")
            s = d[stratum].map({v: i for i, v in enumerate(lev)}).to_numpy(dtype=int)
        return SurvivalData(X, d["time"].to_numpy(), d["event"].to_numpy(), Z, s,
                            tuple(events), tuple(covariates))


def _step(flow, label, df):
    flow.append((label, int(len(df))))
    return df


def _events_matrix(study_dir: Path, samples: pd.Series, genes_mut, genes_amp, genes_del, mutations_required: bool):
    """0/1 candidate events for the given samples (index = PATIENT_ID, values = SAMPLE_ID)."""
    cols = {}
    mut_path = study_dir / "data_mutations.txt"
    if genes_mut:
        if mut_path.exists():
            mut = read_table(mut_path, usecols=["Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"])
            mut = mut[mut.Variant_Classification.isin(NONSYNONYMOUS) & mut.Hugo_Symbol.isin(genes_mut)]
            hit = set(zip(mut.Tumor_Sample_Barcode, mut.Hugo_Symbol))
            for g in genes_mut:
                cols[f"{g}_mut"] = [int((s, g) in hit) for s in samples.to_numpy()]
        elif mutations_required:
            raise FileNotFoundError(f"{mut_path} is missing (download the study tarball)")
        else:
            warnings.warn(f"{mut_path} is missing: mutation events are left out")
    genes_cna = sorted(set(genes_amp) | set(genes_del))
    if genes_cna:
        cna = read_table(study_dir / "data_cna.txt")
        cna = cna.drop(columns=[c for c in ("Entrez_Gene_Id", "Cytoband") if c in cna.columns])
        cna = cna[cna.Hugo_Symbol.isin(genes_cna)].drop_duplicates("Hugo_Symbol").set_index("Hugo_Symbol")
        missing = [g for g in genes_cna if g not in cna.index]
        if missing:
            warnings.warn(f"genes not in the CNA table: {missing}")
        for g in genes_amp:
            if g in cna.index:
                cols[f"{g}_amp"] = (cna.loc[g, samples.to_numpy()].to_numpy() == 2).astype(int)
        for g in genes_del:
            if g in cna.index:
                cols[f"{g}_del"] = (cna.loc[g, samples.to_numpy()].to_numpy() == -2).astype(int)
    return pd.DataFrame(cols, index=samples.index)


def load_tcga_luad(study_dir, *, endpoint: str = "OS", exclude_prior_malignancy: bool = True,
                   exclude_neoadjuvant: bool = True, require_freeze: bool = True, genes_mut=(), genes_amp=(),
                   genes_del=(), mutations_required: bool = True) -> Cohort:
    """TCGA-LUAD (cBioPortal ``luad_tcga_pan_can_atlas_2018``)."""
    study_dir = Path(study_dir)
    flow = []
    p = read_table(study_dir / "data_clinical_patient.txt").set_index("PATIENT_ID")
    s = read_table(study_dir / "data_clinical_sample.txt")
    s = s[s.SAMPLE_TYPE == "Primary"].drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
    d = _step(flow, "patients in the study", p)
    if require_freeze:
        d = _step(flow, "in the PanCanAtlas freeze", d[d.IN_PANCANPATHWAYS_FREEZE == "Yes"])
    tcol, ecol = f"{endpoint}_MONTHS", f"{endpoint}_STATUS"
    d = d.dropna(subset=[tcol, ecol])
    d = _step(flow, f"{endpoint} recorded, time > 0", d[d[tcol] > 0])
    if exclude_neoadjuvant:
        d = _step(flow, "no neoadjuvant treatment", d[d.HISTORY_NEOADJUVANT_TRTYN.astype(str) != "Yes"])
    if exclude_prior_malignancy:
        d = _step(flow, "no prior malignancy", d[~d.PRIOR_DX.astype(str).str.startswith("Yes")])
    seq = read_case_list(study_dir / "case_lists/cases_sequenced.txt")
    cna = read_case_list(study_dir / "case_lists/cases_cna.txt")
    d = d.join(s[["SAMPLE_ID"]], how="inner")
    d = _step(flow, "primary tumour profiled for mutations and CNA", d[d.SAMPLE_ID.isin(seq & cna)])
    st = d.AJCC_PATHOLOGIC_TUMOR_STAGE.astype(str)
    d = d.assign(
        time=d[tcol] / 12.0,
        event=d[ecol].astype(str).str.startswith("1").astype(int),
        age=d.AGE.astype(float),
        age10=(d.AGE.astype(float) - 65.0) / 10.0,
        male=(d.SEX == "Male").astype(int),
        stage_group=np.select([st.str.contains("STAGE IV"), st.str.contains("STAGE III"),
                               st.str.contains("STAGE II"), st.str.contains("STAGE I")],
                              ["IV", "III", "II", "I"], default=None),
    )
    d = _step(flow, "age, sex and stage known", d.dropna(subset=["age", "SEX", "stage_group"]))
    ev = _events_matrix(study_dir, d.SAMPLE_ID, genes_mut, genes_amp, genes_del, mutations_required)
    keep = ["SAMPLE_ID", "time", "event", "age", "age10", "male", "stage_group"]
    return Cohort("tcga_luad", "luad_tcga_pan_can_atlas_2018", endpoint, d[keep].copy(), ev, flow)


def load_metabric(study_dir, *, endpoint: str = "OS", er_positive: bool = True, genes_mut=(), genes_amp=(),
                  genes_del=(), mutations_required: bool = True) -> Cohort:
    """METABRIC (cBioPortal ``brca_metabric``). endpoint "OS" (any death) or "DSS" (death of breast cancer;
    deaths of other causes censored)."""
    study_dir = Path(study_dir)
    flow = []
    p = read_table(study_dir / "data_clinical_patient.txt").set_index("PATIENT_ID")
    s = read_table(study_dir / "data_clinical_sample.txt").drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
    d = _step(flow, "patients in the study", p)
    if er_positive:
        d = _step(flow, "ER positive (IHC)", d[d.ER_IHC.astype(str).str.startswith("Pos")])
    d = d.dropna(subset=["OS_MONTHS", "VITAL_STATUS"])
    d = _step(flow, "survival recorded, time > 0", d[d.OS_MONTHS > 0])
    seq = read_case_list(study_dir / "case_lists/cases_sequenced.txt")
    cna = read_case_list(study_dir / "case_lists/cases_cna.txt")
    d = d.join(s[["SAMPLE_ID", "TUMOR_STAGE"]], how="inner")
    d = _step(flow, "tumour profiled for mutations and CNA", d[d.SAMPLE_ID.isin(seq & cna)])
    if endpoint == "OS":
        event = (d.VITAL_STATUS != "Living").astype(int)
    elif endpoint == "DSS":
        event = (d.VITAL_STATUS == "Died of Disease").astype(int)
    else:
        raise ValueError("endpoint must be 'OS' or 'DSS'")
    stage = d.TUMOR_STAGE.map({0.0: "I", 1.0: "I", 2.0: "II", 3.0: "III", 4.0: "IV"})
    npi = pd.cut(d.NPI, [0, 3.4, 5.4, np.inf], labels=list(NPI_LEVELS)).astype(object)
    d = d.assign(time=d.OS_MONTHS / 12.0, event=event, age=d.AGE_AT_DIAGNOSIS.astype(float),
                 age10=(d.AGE_AT_DIAGNOSIS.astype(float) - 60.0) / 10.0, stage_group=stage, npi_group=npi)
    d = _step(flow, "age and NPI known", d.dropna(subset=["age", "npi_group"]))
    ev = _events_matrix(study_dir, d.SAMPLE_ID, genes_mut, genes_amp, genes_del, mutations_required)
    keep = ["SAMPLE_ID", "time", "event", "age", "age10", "stage_group", "npi_group", "NPI"]
    return Cohort("metabric_er_pos" if er_positive else "metabric", "brca_metabric", endpoint, d[keep].copy(), ev,
                  flow)


def load_cohort(config: dict, data_root="data/raw", **overrides) -> Cohort:
    """Load a cohort from a section of ``configs/cohorts.toml``."""
    cfg = {**config, **overrides}
    study_dir = Path(data_root) / cfg["study"]
    kw = dict(endpoint=cfg.get("endpoint", "OS"), genes_mut=cfg.get("candidate_mut", ()),
              genes_amp=cfg.get("candidate_amp", ()), genes_del=cfg.get("candidate_del", ()),
              mutations_required=cfg.get("mutations_required", True))
    if cfg["study"].startswith("luad_tcga"):
        return load_tcga_luad(study_dir, exclude_prior_malignancy=cfg.get("exclude_prior_malignancy", True),
                              exclude_neoadjuvant=cfg.get("exclude_neoadjuvant", True), **kw)
    if cfg["study"] == "brca_metabric":
        return load_metabric(study_dir, er_positive=cfg.get("er_positive", True), **kw)
    raise ValueError(f"unknown study {cfg['study']}")
