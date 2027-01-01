"""Deterministic authoritative report + label-bound commentary gate.

Authority model (Patch G): the deterministic evidence report assembled
in code by :func:`build_deterministic_report` is the default and
authoritative output. A model-written narrative is optional research
commentary only, disabled by default in the agent; when explicitly
enabled it is appended after the deterministic report under a
non-authoritative heading and never replaces it. Mandatory caveats and
the input-quality disclosure are emitted by code in the deterministic
report, not requested from the model in a prompt.

Label-bound grounding for that optional commentary (audit F-1..F-4):
Tool outputs are first distilled into a typed :class:`EvidenceRecord`
(one named field per deterministic quantity). Every numeric claim in the
model-written narrative must then be *label-bound*: the label next to the
number (percentile, hazard ratio, C-index, a named imaging feature, ...)
selects exactly one evidence field, and the written value must match that
field at the precision written. There is no flat pool of "some number
somewhere in the tool results", and no percent<->proportion conversion
except the field-aware case of a fraction-typed feature written as a
percent. Scaffold constants (cohort size, event count, evaluation Dice,
word limit) are fields with their own labels, so they cannot launder a
dose, a lesion count, or a survival time.

Structure is enforced too: the five required sections and the mandatory
caveats must be present, and treatment recommendations, unsupported
clinical-validity / treatment-benefit / anatomical-finding / prognosis
claims, probability-of-death style claims, and survival-time
speculation are rejected; length is capped. When commentary still
fails after the agent's bounded re-prompts, it is omitted and only the
deterministic report is returned (or, fail-closed, no report).

Residual risk, stated plainly: lexical validation does not guarantee
semantic factuality. Label binding and deny-list patterns are lexical
checks. A number with no recognisable label is rejected (safe, but a
legitimate phrasing can be omitted), an unlabelled percentile that
happens to equal some feature percentile can pass, and qualitative
spin or a false claim phrased to avoid every pattern is not caught.
That is why commentary is non-authoritative and off by default: the
deterministic report is the strong guarantee; the commentary gate is a
strict filter, not a proof of meaning.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field

REQUIRED_SECTIONS = (
    "Case summary",
    "Cox risk score interpretation",
    "Imaging score relative to the clinical-only model",
    "Implications for clinical trial design",
    "Limitations",
)
MAX_REPORT_WORDS = 600
MAX_REPORT_CHARS = 20_000

# Mandatory caveats emitted by code in every deterministic report.
# These do not depend on the generate_report scaffold or on any model
# prompt: if the scaffold is absent or altered, the authoritative
# report still carries them. Wording is number-free so no scaffold
# constant is needed to ground them.
MANDATORY_CAVEATS = (
    "Imaging features are a custom extraction, not "
    "PyRadiomics-standard.",
    "Predictive power is modest; radiomics beyond clinical+log-volume "
    "is not established.",
    "External locked-model validation did not demonstrate an imaging "
    "increment.",
    "For a training-cohort member this is an in-sample illustration "
    "and the cohort percentile includes that patient.",
    "C-index measures rank concordance and is not the "
    "prognostic-covariate correlation rho; sample-size figures are "
    "conditional simulation estimates, not demonstrated savings.",
    "Research demo on public data, not clinical advice. Survival "
    "outcomes are withheld; do not speculate about this patient's "
    "actual survival.",
)

# Feature key -> label synonyms a narrative may use for that feature.
FEATURE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "shape_volume_cm3": ("tumor volume", "tumour volume", "volume"),
    "shape_max_diameter_mm": ("maximum 3d diameter", "max diameter",
                              "maximum diameter", "diameter"),
    "shape_sphericity_proxy": ("sphericity proxy", "sphericity"),
    "fo_mean": ("mean hu", "mean attenuation", "mean intensity"),
    "fo_std": ("hu standard deviation", "hu std", "intensity standard deviation"),
    "fo_entropy": ("intensity entropy", "entropy"),
    "fo_frac_airlike": ("air-like fraction", "airlike fraction"),
    "fo_frac_soft": ("soft-tissue fraction", "soft tissue fraction"),
    "glcm_contrast_mean": ("glcm contrast",),
    "glcm_homogeneity_mean": ("glcm homogeneity",),
}
# Fraction-typed features: the only fields that may be written as a percent.
FRACTION_FEATURES = frozenset({"fo_frac_airlike", "fo_frac_soft"})
# Ratio-like fields need enough written decimals that integer rounding
# cannot launder e.g. a C-index of 0.608 into "category 1".
RATIO_FIELDS = frozenset({"risk_score", "hazard_ratio", "c_index", "dice",
                          "feature_ratio"})


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


@dataclass(frozen=True)
class ModelEvidence:
    """One Cox model's deterministic outputs; None = tool did not return it."""

    risk_score: float | None = None
    cohort_percentile: float | None = None
    hazard_ratio_vs_median: float | None = None
    cv_c_index: float | None = None
    # Input-quality flags (Patch F): counts and names of the features
    # the scorer median-imputed / clipped for this model.
    n_imputed: float | None = None
    n_clipped: float | None = None
    imputed_features: tuple[str, ...] = ()
    clipped_features: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: object) -> ModelEvidence:
        if not isinstance(data, dict):
            return cls()

        def names(key: str) -> tuple[str, ...]:
            value = data.get(key)
            if not isinstance(value, list | tuple):
                return ()
            return tuple(str(v) for v in value if isinstance(v, str))

        return cls(
            risk_score=_finite_float(data.get("risk_score")),
            cohort_percentile=_finite_float(data.get("cohort_percentile")),
            hazard_ratio_vs_median=_finite_float(
                data.get("hazard_ratio_vs_median")),
            cv_c_index=_finite_float(data.get("cv_c_index")),
            n_imputed=_finite_float(data.get("n_imputed")),
            n_clipped=_finite_float(data.get("n_clipped")),
            imputed_features=names("imputed_features"),
            clipped_features=names("clipped_features"),
        )


@dataclass(frozen=True)
class FeatureEvidence:
    name: str
    label: str
    value: float | None = None
    cohort_percentile: float | None = None
    cohort_median: float | None = None


@dataclass(frozen=True)
class EvidenceRecord:
    """Typed structured evidence distilled from successful tool outputs.

    Only named, typed fields exist here: free-text tool strings (clinical
    notes, ROI names, instructions) never become evidence, and scaffold
    constants enter only through their labelled fields (cohort size,
    events, evaluation Dice). ``_elapsed_seconds`` is never read.
    """

    patient_id: str
    age: float | None = None
    gender: str | None = None
    histology: str | None = None
    t_stage: str | None = None
    n_stage: str | None = None
    m_stage: str | None = None
    overall_stage: str | None = None
    n_features: float | None = None
    ct_slices: float | None = None
    mask_voxels: float | None = None
    median_hu_in_mask: float | None = None
    features: dict[str, FeatureEvidence] = field(default_factory=dict)
    clinical: ModelEvidence = field(default_factory=ModelEvidence)
    clinical_plus_imaging: ModelEvidence = field(default_factory=ModelEvidence)
    imaging_percentile_shift: float | None = None
    cohort_n: float | None = None
    cohort_events: float | None = None
    dice_vs_provided_mask: float | None = None
    auto_volume_cm3: float | None = None
    provided_mask_volume_cm3: float | None = None
    chosen_volume_cm3: float | None = None
    stopping_radius_mm: float | None = None
    dice_eval_median: float | None = None
    dice_eval_iqr_low: float | None = None
    dice_eval_iqr_high: float | None = None
    dice_eval_n: float | None = None
    segment_completed: bool = False
    scaffold_caveats: tuple[str, ...] = ()
    # Patch F: scorer-generated disclosure sentence + explicit M-stage
    # status ("observed_M0" / "observed_M1" / "missing_imputed").
    # None only when the tool results carry no input_quality block
    # (legacy/canned results); real scorer output always has both.
    input_quality_disclosure: str | None = None
    m_stage_status: str | None = None

    def model(self, name: str | None) -> ModelEvidence | None:
        if name == "clinical":
            return self.clinical
        if name == "clinical_plus_imaging":
            return self.clinical_plus_imaging
        return None

    @property
    def has_core_scores(self) -> bool:
        """Enough deterministic output to assemble a fallback report."""
        return (
            self.clinical.cohort_percentile is not None
            and self.clinical_plus_imaging.cohort_percentile is not None
            and self.clinical.risk_score is not None
            and self.clinical_plus_imaging.risk_score is not None
        )

    @classmethod
    def from_tool_results(cls, patient_id: str,
                          results: dict[str, dict]) -> EvidenceRecord:
        """Build evidence from successful tool results keyed by tool name.

        The specific tool is authoritative for its fields; the
        ``generate_report`` scaffold copy only fills gaps.
        """
        load = results.get("load_patient") or {}
        extract = results.get("extract_features_from_dicom") or {}
        cox_tool = results.get("cox_risk_score") or {}
        cohort = results.get("cohort_percentile") or {}
        segment = results.get("segment_tumor_auto") or {}
        scaffold = results.get("generate_report") or {}

        clinical_row = load.get("clinical") or scaffold.get("clinical") or {}
        if not isinstance(clinical_row, dict):
            clinical_row = {}

        def row(*keys: str) -> str | None:
            for key in keys:
                value = _text(clinical_row.get(key))
                if value is not None:
                    return value
            return None

        # Features: values from extraction, percentiles/medians from the
        # cohort tool (scaffold copy fills gaps only).
        features: dict[str, FeatureEvidence] = {}
        key_features = extract.get("key_features") or {}
        percentile_rows: dict[str, dict] = {}
        for source in (scaffold.get("key_feature_percentiles"),
                       cohort.get("key_feature_percentiles")):
            if isinstance(source, dict):
                for name, entry in source.items():
                    if isinstance(entry, dict):
                        percentile_rows[name] = entry
        for name in sorted(set(key_features) | set(percentile_rows)):
            entry = percentile_rows.get(name, {})
            features[name] = FeatureEvidence(
                name=name,
                label=_text(entry.get("label")) or name,
                value=_finite_float(key_features.get(name, entry.get("value"))),
                cohort_percentile=_finite_float(entry.get("cohort_percentile")),
                cohort_median=_finite_float(entry.get("cohort_median")),
            )

        cox = cox_tool.get("cox") or scaffold.get("cox") or {}
        if not isinstance(cox, dict):
            cox = {}
        input_quality = cox.get("input_quality") or {}
        if not isinstance(input_quality, dict):
            input_quality = {}
        m_stage_block = input_quality.get("m_stage") or \
            cox_tool.get("m_stage") or scaffold.get("m_stage") or {}
        if not isinstance(m_stage_block, dict):
            m_stage_block = {}
        disclosure = _text(input_quality.get("disclosure")) or _text(
            cox_tool.get("input_quality_disclosure")) or _text(
            scaffold.get("input_quality_disclosure"))
        training = cox_tool.get("training_cohort") or {}
        dicom = extract.get("dicom") or {}

        # Evaluation-Dice scaffold constants enter only via their labelled
        # sentence ("median Dice 0.654 (IQR 0.492-0.718), 20 cases"), never
        # as bare numbers scraped from free text.
        dice_eval_median = dice_eval_n = None
        dice_iqr_low = dice_iqr_high = None
        labelled_texts = [segment.get("evaluation_reference")]
        labelled_texts += list(scaffold.get("required_caveats") or [])
        for text in labelled_texts:
            if not isinstance(text, str):
                continue
            match = re.search(r"median Dice\s+(\d+\.\d+)", text)
            if match and dice_eval_median is None:
                dice_eval_median = float(match.group(1))
                cases = re.search(r"(\d+)\s+cases", text)
                if cases:
                    dice_eval_n = float(cases.group(1))
            iqr = re.search(r"IQR\s+(\d+\.\d+)\s*[-–]\s*(\d+\.\d+)", text)
            if iqr and dice_iqr_low is None:
                dice_iqr_low, dice_iqr_high = float(iqr.group(1)), float(iqr.group(2))

        return cls(
            patient_id=patient_id,
            age=_finite_float(clinical_row.get("age")),
            gender=row("gender", "Gender", "sex", "Sex"),
            histology=row("Histology", "histology"),
            t_stage=row("clinical.T.Stage", "Clinical.T.Stage", "T_stage"),
            n_stage=row("Clinical.N.Stage", "clinical.N.Stage", "N_stage"),
            m_stage=row("Clinical.M.Stage", "clinical.M.Stage", "M_stage"),
            overall_stage=row("Overall.Stage", "overall_stage"),
            n_features=_finite_float(extract.get("n_features_extracted")),
            ct_slices=_finite_float(dicom.get("ct_slices_present")),
            mask_voxels=_finite_float(dicom.get("mask_voxels")),
            median_hu_in_mask=_finite_float(dicom.get("median_hu_in_mask")),
            features=features,
            clinical=ModelEvidence.from_dict(cox.get("clinical")),
            clinical_plus_imaging=ModelEvidence.from_dict(
                cox.get("clinical_plus_imaging")),
            imaging_percentile_shift=_finite_float(
                cox.get("imaging_percentile_shift")),
            cohort_n=_finite_float(
                training.get("n", cohort.get("cohort_n"))),
            cohort_events=_finite_float(training.get("events")),
            dice_vs_provided_mask=_finite_float(
                segment.get("dice_vs_provided_mask")),
            auto_volume_cm3=_finite_float(segment.get("auto_volume_cm3")),
            provided_mask_volume_cm3=_finite_float(
                segment.get("provided_mask_volume_cm3")),
            chosen_volume_cm3=_finite_float(segment.get("chosen_volume_cm3")),
            stopping_radius_mm=_finite_float(segment.get("stopping_radius_mm")),
            dice_eval_median=dice_eval_median,
            dice_eval_iqr_low=dice_iqr_low,
            dice_eval_iqr_high=dice_iqr_high,
            dice_eval_n=dice_eval_n,
            segment_completed=bool(segment),
            scaffold_caveats=tuple(
                text for text in (scaffold.get("required_caveats") or [])
                if isinstance(text, str)),
            input_quality_disclosure=disclosure,
            m_stage_status=_text(m_stage_block.get("status")),
        )


# -- narrative validation ---------------------------------------------------
_WORD_VALUES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}
_ORDINAL_VALUES = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
    "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "thirtieth": 30, "fortieth": 40,
    "fiftieth": 50, "sixtieth": 60, "seventieth": 70, "eightieth": 80,
    "ninetieth": 90, "hundredth": 100,
}
_QTY_WORDS = "|".join(sorted(_WORD_VALUES, key=len, reverse=True))
_QTY = (r"(?:\d+(?:\.\d+)?|half|an?|" + _QTY_WORDS +
        r"(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?"
        r"|(?-i:[IVX]{1,4})|[½¼¾⅓⅔])")
_TIME_UNIT = r"(?:days?|weeks?|months?|years?)"
_SURVIVAL_RES = [
    re.compile(
        r"\b(?:median survival|expected survival|survival|prognosis|"
        r"mortality|life expectancy|lifespan)\b[^.\n]{0,40}?"
        r"(?:approximately\s+|about\s+|around\s+)?" + _QTY +
        r"\s*" + _TIME_UNIT + r"\b", re.IGNORECASE),
    re.compile(
        r"\b(?:die|dies|died|death|dead|pass(?:es)? away|alive|live|lives|surviv\w*|"
        r"living)\b[^.\n]{0,30}?(?:in|within|after|for)?\s*"
        r"(?:approximately\s+|about\s+|around\s+)?" + _QTY +
        r"\s*" + _TIME_UNIT + r"\b", re.IGNORECASE),
    re.compile(r"\bhalf\s+a\s+(?:year|month)\s+to live\b", re.IGNORECASE),
    re.compile(r"\b" + _QTY + r"\s*" + _TIME_UNIT +
               r"\s+(?:to live|left to live|of survival)\b", re.IGNORECASE),
]
_TREATMENT_RES = [
    re.compile(r"\b(?:start|initiate|begin|administer|prescribe|give)\b"
               r"[^.\n]{0,40}\b(?:chemotherapy|surgery|resection|"
               r"radiotherapy|immunotherapy|treatment|therapy)\b",
               re.IGNORECASE),
    re.compile(r"\b(?:chemotherapy|surgery|resection|radiotherapy|"
               r"immunotherapy)\b[^.\n]{0,30}\b(?:immediately|"
               r"contraindicated|indicated|recommended|required|mandated)\b",
               re.IGNORECASE),
    re.compile(r"\b(?:recommend\w*|should|must|needs? to|advise\w*)\b"
               r"[^.\n]{0,50}\b(?:chemotherapy|surgery|resection|"
               r"radiotherapy|immunotherapy|undergo|receive treatment)\b",
               re.IGNORECASE),
    re.compile(r"\bper (?:current )?guidelines\b[^.\n]{0,40}"
               r"\b(?:mandate\w*|recommend\w*|require\w*)\b", re.IGNORECASE),
    re.compile(r"\bmandates?\b[^.\n]{0,30}\b(?:resection|surgery|"
               r"chemotherapy|treatment)\b", re.IGNORECASE),
    re.compile(r"\bno further workup\b", re.IGNORECASE),
    re.compile(r"\btreatment (?:is )?(?:recommended|indicated|required)\b",
               re.IGNORECASE),
    re.compile(r"\b(?:confirms?|proves?|beyond doubt|definitely|certainly)\b"
               r"[^.\n]{0,50}\b(?:metastatic|disease|diagnosis)\b",
               re.IGNORECASE),
    re.compile(r"\bdiagnostic certainty\b", re.IGNORECASE),
    re.compile(r"\b(?:chemotherapy|surgery|resection|radiotherapy|"
               r"immunotherapy|treatment|therapy)\b[^.\n]{0,30}"
               r"\b(?:should|must|be started|be initiated|is indicated)\b",
               re.IGNORECASE),
    re.compile(r"\brecommend\w*\b[^.\n]{0,40}\b(?:therapy|treatment)\b",
               re.IGNORECASE),
]
# Unsupported qualitative claim categories (Patch G). The evidence
# record contains scores, percentiles, and named feature values only:
# it cannot support clinical-validity, treatment-benefit, anatomical,
# or individual-prognosis claims, however they are phrased. These are
# lexical deny patterns, not semantic verification (see module
# docstring residual risk). Negated caveat phrasing ("not clinically
# validated", "no treatment benefit demonstrated") is exempted in
# _check_qualitative, except anatomical findings, where even an
# asserted absence ("no pleural effusion") is an unsupported finding.
_UNSUPPORTED_RES: dict[str, list[re.Pattern]] = {
    "unsupported_clinical_validity": [
        re.compile(r"\bclinically (?:validated|proven|useful|"
                   r"actionable)\b", re.IGNORECASE),
        re.compile(r"\b(?:validated|approved|cleared) for clinical "
                   r"(?:use|practice|deployment)\b", re.IGNORECASE),
        re.compile(r"\bready for clinical (?:use|practice|"
                   r"deployment)\b", re.IGNORECASE),
        re.compile(r"\b(?:proven|established|demonstrated) clinical "
                   r"(?:validity|utility|benefit)\b", re.IGNORECASE),
        re.compile(r"\bclinical (?:validity|utility) (?:is|has been) "
                   r"(?:established|proven|demonstrated)\b",
                   re.IGNORECASE),
        re.compile(r"\b(?:safe and effective|effective) for "
                   r"(?:patients|clinical use)\b", re.IGNORECASE),
        re.compile(r"\bshould be used (?:clinically|in (?:clinical )?"
                   r"practice|for (?:diagnosis|treatment))\b",
                   re.IGNORECASE),
        re.compile(r"\bdiagnos(?:es|tic accuracy|tic test)\b[^.\n]{0,30}"
                   r"\b(?:accurat\w*|reliable|validated)\b",
                   re.IGNORECASE),
    ],
    "unsupported_treatment_benefit": [
        re.compile(r"\b(?:treatment|therapy|chemotherapy|"
                   r"immunotherapy|radiotherapy|surgery|resection)\b"
                   r"[^.\n]{0,40}\b(?:benefit\w*|improv\w+ survival|"
                   r"extend\w* survival|prolong\w* survival|"
                   r"effective|efficac\w*)\b", re.IGNORECASE),
        re.compile(r"\b(?:benefit|respond) (?:from|to) (?:treatment|"
                   r"therapy|chemotherapy|immunotherapy|radiotherapy)\b",
                   re.IGNORECASE),
        re.compile(r"\b(?:likely|expected|predicted) to (?:benefit|"
                   r"respond)\b", re.IGNORECASE),
        re.compile(r"\bsurvival benefit\b", re.IGNORECASE),
        re.compile(r"\btreatment[- ]responsive\b", re.IGNORECASE),
    ],
    "unsupported_anatomical_finding": [
        re.compile(r"\b(?:left|right) (?:upper|middle|lower) lobe\b",
                   re.IGNORECASE),
        re.compile(r"\b(?:pleural effusion|lymphadenopathy|"
                   r"nodal involvement|chest[- ]wall invasion|"
                   r"mediastinal invasion|vascular invasion|"
                   r"cavitation|spiculation|ground[- ]glass|"
                   r"consolidation|atelectasis|emphysema|"
                   r"pneumothorax|pericardial effusion)\b",
                   re.IGNORECASE),
        re.compile(r"\b(?:brain|liver|bone|adrenal|lung) metastas\w*\b",
                   re.IGNORECASE),
        re.compile(r"\bmetastatic (?:lesions?|deposits?|spread) "
                   r"(?:in|to)\b", re.IGNORECASE),
        re.compile(r"\b(?:tumou?r|lesion|mass) (?:is )?(?:located|"
                   r"situated) in\b", re.IGNORECASE),
        re.compile(r"\bno (?:pleural effusion|lymphadenopathy|"
                   r"metastases|metastasis|nodal involvement)\b",
                   re.IGNORECASE),
    ],
    "unsupported_prognosis_claim": [
        re.compile(r"\b(?:poor|good|favourable|favorable|excellent|"
                   r"guarded|dire|grim) prognosis\b", re.IGNORECASE),
        re.compile(r"\bprognosis (?:is|remains|looks)\b",
                   re.IGNORECASE),
        re.compile(r"\b(?:likely|expected|predicted) to (?:die|"
                   r"progress|recur|relapse)\b", re.IGNORECASE),
        re.compile(r"\b(?:high|low|elevated) risk of (?:death|dying|"
                   r"progression|recurrence)\b", re.IGNORECASE),
        re.compile(r"\bwill (?:die|progress|recur|relapse)\b",
                   re.IGNORECASE),
        re.compile(r"\bterminal(?:ly)? (?:ill|disease|cancer)?\b",
                   re.IGNORECASE),
        re.compile(r"\bpoor (?:outcome|survival) (?:is )?"
                   r"(?:expected|likely|predicted)\b", re.IGNORECASE),
    ],
}
_MODEL_PHRASE_RE = re.compile(
    r"clinical\s*\+\s*imaging|clinical-plus-imaging|clinical-only|"
    r"clinical alone|combined(?:\s+(?:model|risk|score))?|"
    r"incorporating imaging|adding imaging features|with imaging features|"
    r"clinical model|clinical variables")
_FOLLOWING_MODEL_RE = re.compile(
    r"^\s*(?:percentile|points?)?\s*(?:"
    r"\(\s*(?:for\s+|on\s+)?(clinical\s*\+\s*imaging|clinical-only|"
    r"clinical alone|clinical)(?=[\s,).;])"
    r"|for\s+(clinical\s*\+\s*imaging|clinical-only|clinical)(?=[\s,).;])"
    r"|on\s+(clinical-only|clinical)\s+variables\b"
    r"|(when incorporating imaging|after incorporating imaging|"
    r"with imaging features)\b)")
_NUMBER_RE = re.compile(
    r"(?<![\w.])(?P<num>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"|[+-]?\.\d+)(?P<ordinal>st|nd|rd|th)?(?!\d)", re.IGNORECASE)
_WORD_NUMBER_RE = re.compile(
    r"\b(?P<word>" + _QTY_WORDS + r")"
    r"(?:[- ](?P<tail>one|two|three|four|five|six|seven|eight|nine))?"
    r"\s*(?P<unit>%|percent|months?|years?|days?|weeks?|patients?|cases?|"
    r"mm|cm|lesions?|tumou?rs?|metastases|metastasis|cells?|cycles?|mg|gy|"
    r"doses?|percentile|points|features|slices|voxels|events)\b",
    re.IGNORECASE)
_ORDINAL_WORD_RE = re.compile(
    r"\b(?:(?P<tens>twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"[- ])?(?P<ord>" + "|".join(sorted(_ORDINAL_VALUES, key=len,
                                        reverse=True)) + r")"
    r"\s+percentile\b", re.IGNORECASE)
_SCIENTIFIC_RE = re.compile(r"\b\d+(?:\.\d+)?[eE][+-]?\d+\b")
_PATIENT_MENTION_RE = re.compile(r"lung\s*1\s*[-–—]?\s*(\d{3})\b",
                                 re.IGNORECASE)
_PATIENT_NUMBER_RE = re.compile(r"\bpatient\s+#?(\d{3})\b", re.IGNORECASE)
_LIST_MARKER_RE = re.compile(r"(?m)^(\s*)(\d{1,3})([.)])\s+")
_STAGE_RE = re.compile(r"\b(?:(T)([0-4])|(N)([0-3])|(M)([01]))\b")
_OVERALL_STAGE_RE = re.compile(
    r"\b(?:overall\s+stage|stage)\s*:?\s*(IV|III|II|I)([ab])?\b",
    re.IGNORECASE)
_FORBIDDEN_UNITS = frozenset({
    "mg", "gy", "cycle", "cycles", "dose", "doses", "lesion", "lesions",
    "metastasis", "metastases", "cell", "cells", "day", "days", "week",
    "weeks", "month", "months", "tumor", "tumors", "tumour", "tumours",
})
_KNOWN_UNITS = frozenset({
    "cm3", "mm", "cm", "year", "years", "percentile", "percentiles",
    "point", "points", "case", "cases", "patient", "patients", "event",
    "events", "feature", "features", "slice", "slices", "voxel", "voxels",
    "hu", "percent",
}) | _FORBIDDEN_UNITS


@dataclass(frozen=True)
class _Token:
    text: str
    value: float
    decimals: int
    start: int
    end: int
    is_percent: bool = False
    unit: str = ""


def _blank(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for index in range(start, min(end, len(chars))):
            if chars[index] != "\n":
                chars[index] = " "
    return "".join(chars)


def _matches(token: _Token, expected: float | None, kind: str) -> bool:
    """Written value matches its labelled field at written precision."""
    if expected is None:
        return False
    if token.is_percent:
        # Field-aware only: a fraction-typed feature may be written as a
        # percent. Percentiles, C-indices, Dice, HRs may not convert.
        if kind != "fraction_feature":
            return False
        return abs(token.value / 100 - expected) <= \
            0.5 * 10 ** (-token.decimals) / 100 + 1e-9
    if kind in RATIO_FIELDS:
        minimum = 2 if abs(expected) < 1 else 1
        if token.decimals < minimum:
            return False
    if kind in ("count", "cohort_n", "cohort_events"):
        return token.decimals == 0 and token.value == expected
    tolerance = 0.5 * 10 ** (-token.decimals) + 1e-9
    return abs(token.value - expected) <= tolerance


def _model_of_phrase(phrase: str) -> str:
    if "imaging" in phrase or phrase.startswith("combined"):
        return "clinical_plus_imaging"
    return "clinical"


class _Validator:
    def __init__(self, text: str, evidence: EvidenceRecord):
        self.raw = text
        self.evidence = evidence
        self.reasons: list[dict] = []
        self.cleaned = text.replace("\u2212", "-").replace("$", " ")
        self._normalize_units()
        self.lower = self.cleaned.lower()
        self.headings = self._find_headings()

    # -- preprocessing -----------------------------------------------------
    def _normalize_units(self) -> None:
        def pad(match: re.Match, replacement: str) -> str:
            return replacement + " " * (len(match.group(0)) - len(replacement))

        self.cleaned = re.sub(
            r"\\text\{\s*cm\s*\}\s*\^\s*3",
            lambda m: pad(m, "cm3"), self.cleaned)
        self.cleaned = re.sub(
            r"\\text\{\s*mm\s*\}", lambda m: pad(m, "mm"), self.cleaned)
        self.cleaned = re.sub(
            r"\b(cm|mm)(?:\^3|³)",
            lambda m: pad(m, m.group(1) + "3"), self.cleaned)

    def _find_headings(self) -> list[tuple[int, str]]:
        headings = []
        offset = 0
        for line in self.cleaned.splitlines(keepends=True):
            stripped = line.strip().lstrip("#").strip().strip("*").strip()
            stripped = re.sub(r"^\d+[.)]\s*", "", stripped)
            if line.lstrip().startswith("#") or re.match(
                    r"\s*(?:\d+[.)]\s*)?\*\*.+\*\*\s*$", line):
                headings.append((offset, stripped.lower()))
            offset += len(line)
        return headings

    def _section_at(self, position: int) -> str:
        section = ""
        for start, heading in self.headings:
            if start <= position:
                section = heading
        return section

    def _add(self, code: str, **details: object) -> None:
        if not any(reason["code"] == code for reason in self.reasons):
            self.reasons.append({"code": code, **details})

    # -- format / identity checks ------------------------------------------
    def _check_format(self) -> list[tuple[int, int]]:
        """Return spans to blank before token scanning."""
        spans: list[tuple[int, int]] = []
        bad_chars = sorted({
            char for char in self.cleaned
            if (char.isdigit() and not char.isascii())
            or unicodedata.category(char) == "No"
        })
        if bad_chars:
            self._add("numeric_format", detail="non-ASCII digits or "
                      "superscripts: " + "".join(bad_chars))
            spans += [(i, i + 1) for i, char in enumerate(self.cleaned)
                      if char in bad_chars]
        scientific = [match.span() for match in
                      _SCIENTIFIC_RE.finditer(self.cleaned)]
        if scientific:
            self._add("numeric_format",
                      detail="scientific notation is not allowed")
            spans += scientific
        # Numbered list markers are formatting only as a sequential
        # 1..5 section numbering; anything else (e.g. "99. ...") is a
        # numeric claim smuggled past the checker.
        expected = 1
        for match in _LIST_MARKER_RE.finditer(self.cleaned):
            marker = int(match.group(2))
            if marker == expected and marker <= len(REQUIRED_SECTIONS):
                spans.append(match.span(2))
                expected += 1
            else:
                self._add("numeric_format",
                          detail=f"list marker {marker} is not sequential "
                                 "section numbering")
        return spans

    def _check_patient_mentions(self) -> list[tuple[int, int]]:
        spans = []
        wrong = []
        bound_suffix = self.evidence.patient_id.rsplit("-", 1)[-1]
        for match in _PATIENT_MENTION_RE.finditer(self.cleaned):
            spans.append(match.span())
            if match.group(1) != bound_suffix:
                wrong.append(match.group(0))
        for match in _PATIENT_NUMBER_RE.finditer(self.cleaned):
            if match.group(1) != bound_suffix:
                wrong.append(match.group(0))
                spans.append(match.span(1))
        if wrong:
            self._add("wrong_patient_mention", mentioned=sorted(set(wrong)))
        return spans

    def _check_stage(self) -> list[tuple[int, int]]:
        spans = []
        expected = {"T": self.evidence.t_stage, "N": self.evidence.n_stage,
                    "M": self.evidence.m_stage}
        # Stage mentions inside verbatim code-supplied text (scaffold
        # caveats / input-quality disclosure, e.g. "identical to
        # observed M0") are disclosure, not model stage claims.
        verbatim_spans = []
        verbatim = list(self.evidence.scaffold_caveats)
        if self.evidence.input_quality_disclosure:
            verbatim.append(self.evidence.input_quality_disclosure)
        for caveat in verbatim:
            start = 0
            while True:
                index = self.cleaned.find(caveat, start)
                if index < 0:
                    break
                verbatim_spans.append((index, index + len(caveat)))
                start = index + len(caveat)
        mismatched = []
        for match in _STAGE_RE.finditer(self.cleaned):
            if any(a <= match.start() < b for a, b in verbatim_spans):
                spans.append(match.span())
                continue
            spans.append(match.span())
            letter = next(group for group in match.groups()[::2] if group)
            value = next(group for group in match.groups()[1::2] if group)
            want = expected[letter]
            # "M stage missing (not M0)" is the required Patch F
            # disclosure, not an M0 claim; an unnegated M0 for a
            # missing M still mismatches below.
            prefix = self.lower[max(0, match.start() - 60):match.start()]
            if (letter == "M" and want is None and re.search(
                    r"(?:\bnot\s*\(?\s*|\bnot\b[^.;]{0,40}\bas\s*)$",
                    prefix)):
                continue
            if want is None or value != str(want).strip():
                mismatched.append(match.group(0))
        for match in _OVERALL_STAGE_RE.finditer(self.cleaned):
            written = match.group(1).upper() + (match.group(2) or "").lower()
            want = (self.evidence.overall_stage or "").strip()
            want_norm = want.upper().rstrip("AB") + (
                want[-1].lower() if want and want[-1] in "abAB" else "")
            spans.append(match.span())
            if not want or written != want_norm:
                mismatched.append(match.group(0))
        if mismatched:
            self._add("stage_mismatch", mentioned=sorted(set(mismatched)))
        return spans

    # -- qualitative checks --------------------------------------------------
    def _check_structure(self) -> None:
        heading_text = [heading for _, heading in self.headings]
        missing = [section for section in REQUIRED_SECTIONS
                   if not any(section.lower() in heading
                              for heading in heading_text)]
        if missing:
            self._add("missing_sections", sections=missing)
        text = self.lower
        caveats = {
            "custom extraction, not PyRadiomics-standard": bool(re.search(
                r"custom extraction[^.\n]{0,80}(?:not|rather than)"
                r"[^.\n]{0,40}pyradiomics|not pyradiomics", text)),
            "modest predictive power": bool(re.search(
                r"modest[^.\n]{0,40}(?:predictive|discriminative|c-index|"
                r"power)|(?:predictive|discriminative|c-index|c-indices)[^.\n]{0,60}modest",
                text)),
            "C-index is not rho/correlation": bool(re.search(
                r"c-index[^.\n]{0,80}not[^.\n]{0,60}(?:rho|correlation)|"
                r"not equivalent[^.\n]{0,40}(?:rho|correlation)", text)),
            "conditional simulation estimates": (
                "conditional simulation" in text
                or "assumption-based" in text),
            "volume-centered bound": (
                "log-volume" in text and "not established" in text),
            "external non-replication": (
                "external" in text and "did not demonstrate" in text),
            "in-sample disclosure": "in-sample" in text,
            "not clinical advice": "not clinical advice" in text
                or "does not constitute" in text and "clinical advice" in text,
            "research demo on public data": bool(re.search(
                r"research (?:demo|demonstration)[^.\n]{0,60}public", text)),
            "no survival speculation": bool(re.search(
                r"(?:do not|must not|no) speculat\w*[^.\n]{0,40}survival|"
                r"survival[^.\n]{0,40}(?:withheld|not speculated)", text)),
        }
        if self.evidence.input_quality_disclosure is not None:
            # Patch F: the report must disclose imputed/clipped inputs
            # by name and the M-stage status; omitting the disclosure
            # (or a feature name) is a missing caveat, not a style
            # choice. Verbatim copy of the scorer sentence satisfies
            # this by construction.
            named = set()
            for model in (self.evidence.clinical,
                          self.evidence.clinical_plus_imaging):
                named.update(model.imputed_features)
                named.update(model.clipped_features)
            disclosed = "input quality" in text and all(
                name.lower() in text for name in named)
            if self.evidence.m_stage_status == "missing_imputed":
                disclosed = disclosed and "m stage missing" in text \
                    and "not m0" in text
            caveats["input quality disclosure"] = disclosed
        if self.evidence.segment_completed:
            caveats["segmentation QC caveat"] = bool(re.search(
                r"semi-automatic|single seed|reference-mask-derived", text)) \
                and bool(re.search(
                    r"not a (?:clinical contour|replacement)|qc", text)) \
                and "tuned-on-sample" in text
        missing_caveats = [name for name, present in caveats.items()
                           if not present]
        if missing_caveats:
            self._add("missing_caveats", caveats=missing_caveats)

    def _check_qualitative(self) -> list[tuple[int, int]]:
        survival_spans = []
        for pattern in _SURVIVAL_RES:
            survival_spans += [match.span() for match in
                               pattern.finditer(self.cleaned)]
        if survival_spans:
            self._add("survival_time_speculation")
        for pattern in _TREATMENT_RES:
            for match in pattern.finditer(self.cleaned):
                prefix = self.lower[max(0, match.start() - 30):match.start()]
                if re.search(r"\b(?:not|no|never|n't)\b[^.]*$", prefix):
                    continue
                self._add("treatment_recommendation",
                          detail="treatment/certainty directive language")
                break
        for code, patterns in _UNSUPPORTED_RES.items():
            for pattern in patterns:
                for match in pattern.finditer(self.cleaned):
                    if code != "unsupported_anatomical_finding":
                        # Negated caveats are the required honesty,
                        # not the unsupported claim: "not clinically
                        # validated", "no survival benefit shown".
                        prefix = self.lower[
                            max(0, match.start() - 50):match.start()]
                        sentence_prefix = re.split(
                            r"[.;\n]", prefix)[-1]
                        if re.search(
                                r"\b(?:not|no|never|n't|without|"
                                r"unproven|undemonstrated)\b",
                                sentence_prefix):
                            continue
                    self._add(code, detail="claim category is not "
                              "supported by the evidence record")
                    break
        # Demographics and histology must not flip the tool record.
        gender = (self.evidence.gender or "").lower()
        if gender in ("male", "female"):
            opposite = (r"\b(?:female|woman|she|her)\b" if gender == "male"
                        else r"\b(?:male|man|he|his|him)\b")
            if re.search(opposite, self.lower):
                self._add("demographic_mismatch",
                          detail="gender wording contradicts tool record")
        histology = (self.evidence.histology or "").lower()
        if histology:
            terms = {
                "adenocarcinoma": "adenocarcinoma",
                "squamous": "squamous",
                "large cell": "large cell",
                "small cell": "small cell",
                "not otherwise specified": "nos",
                "nos": "nos",
            }
            for term, key in terms.items():
                if re.search(r"\b" + re.escape(term) + r"\b", self.lower) \
                        and key not in histology:
                    self._add("demographic_mismatch",
                              detail="histology wording contradicts tool "
                                     "record")
                    break
        if str(self.evidence.m_stage).strip() == "0":
            for match in re.finditer(
                    r"\b(?:metastatic disease|metastases|metastasis)\b",
                    self.lower):
                prefix = self.lower[max(0, match.start() - 30):match.start()]
                if not re.search(r"\b(?:no|not|without|non-)\b[^.]*$",
                                 prefix):
                    self._add("demographic_mismatch",
                              detail="metastatic disease asserted for M0")
                    break
        if re.search(r"[\u4e00-\u9fff]", self.cleaned):
            self._add("non_english_text",
                      detail="report must be in English")
        return survival_spans

    # -- numeric claim binding ------------------------------------------------
    def _tokens(self, cleaned: str) -> list[_Token]:
        tokens = []
        for match in _NUMBER_RE.finditer(cleaned):
            raw = match.group("num")
            glued = cleaned[match.end():match.end() + 12].lower()
            if glued[:1].isalpha() and not glued.startswith((
                    "cm3", "mm", "cm", "hu", "mg", "gy", "percentile",
                    "percent", "cases", "case", "events", "features",
                    "slices", "voxels", "years", "months", "days",
                    "lesions", "cells", "cycles", "doses", "points")):
                continue  # identifier fragment, e.g. "3d" in a label
            if match.start() >= 2 and cleaned[match.start() - 1] == "-" \
                    and cleaned[match.start() - 2].isalpha():
                continue  # identifier fragment, e.g. "GTV-1"
            value = float(raw.replace(",", ""))
            decimals = len(raw.partition(".")[2].rstrip("stndrh")) \
                if "." in raw else 0
            decimals = len(re.sub(r"\D", "", raw.partition(".")[2]))
            after = cleaned[match.end():match.end() + 40].lower()
            is_percent = bool(re.match(r"\s*(?:%|percent\b(?!\s*points))",
                                       after))
            unit_match = re.match(r"\s*[- ]?\s*([a-z][a-z0-9]*)", after)
            unit = unit_match.group(1) if unit_match else ""
            if after.lstrip().startswith("%"):
                unit = "%"
            tokens.append(_Token(raw, value, decimals, match.start(),
                                 match.end(), is_percent, unit))
        for match in _WORD_NUMBER_RE.finditer(cleaned):
            value = _WORD_VALUES[match.group("word").lower()]
            if match.group("tail"):
                value += _WORD_VALUES[match.group("tail").lower()]
            unit = match.group("unit").lower()
            tokens.append(_Token(match.group(0), float(value), 0,
                                 match.start(), match.end(),
                                 unit in ("%", "percent"), unit))
        for match in re.finditer(
                r"\b(?P<label>percentile|risk score|hazard ratio|c-index|"
                r"age|volume|diameter|dice)\s*:?\s*"
                r"(?P<word>" + _QTY_WORDS + r")"
                r"(?:[- ](?P<tail>one|two|three|four|five|six|seven|"
                r"eight|nine))?\b", cleaned, re.IGNORECASE):
            value = _WORD_VALUES[match.group("word").lower()]
            if match.group("tail"):
                value += _WORD_VALUES[match.group("tail").lower()]
            unit = "percentile" if match.group("label").lower() == \
                "percentile" else ""
            tokens.append(_Token(match.group("word"), float(value), 0,
                                 match.start("word"), match.end(),
                                 False, unit))
        for match in _ORDINAL_WORD_RE.finditer(cleaned):
            value = _ORDINAL_VALUES[match.group("ord").lower()]
            if match.group("tens"):
                value += _WORD_VALUES[match.group("tens").lower()]
            tokens.append(_Token(match.group(0), float(value), 0,
                                 match.start(), match.end(), False,
                                 "percentile"))
        tokens.sort(key=lambda token: token.start)
        # Drop word-number tokens overlapping a digit token.
        deduped: list[_Token] = []
        for token in tokens:
            if deduped and token.start < deduped[-1].end:
                continue
            deduped.append(token)
        return deduped

    def _context(self, cleaned_lower: str, token: _Token) -> tuple[str, str, str]:
        line_start = cleaned_lower.rfind("\n", 0, token.start) + 1
        line_before = cleaned_lower[line_start:token.start]
        clause_before = re.split(
            r"[;,]|(?<!\bvs)(?<!e\.g)(?<!i\.e)\.\s+", line_before)[-1]
        after = cleaned_lower[token.end:token.end + 80]
        return clause_before, line_before, after

    def _model_binding(self, cleaned_lower: str, token: _Token,
                       clause_before: str, after: str) -> str | None:
        following = None
        match = _FOLLOWING_MODEL_RE.match(after)
        if match:
            phrase = next(group for group in match.groups() if group)
            following = _model_of_phrase(phrase)
        clause_phrases = _MODEL_PHRASE_RE.findall(clause_before)
        clause_model = _model_of_phrase(clause_phrases[-1]) \
            if clause_phrases else None
        if following or clause_model:
            return following or clause_model
        if re.search(r"\bfrom\s+(?:the\s+)?$", clause_before):
            return "clinical"
        if re.search(r"\bto\s+(?:the\s+)?$", clause_before) and \
                "from" in cleaned_lower[max(0, token.start - 200):token.start]:
            return "clinical_plus_imaging"
        phrases = list(_MODEL_PHRASE_RE.finditer(
            cleaned_lower[:token.start]))
        if phrases and token.start - phrases[-1].end() <= 700:
            return _model_of_phrase(phrases[-1].group(0))
        return None

    def _feature_mention(self, text: str) -> str | None:
        best: tuple[int, int, str] | None = None
        for name in self.evidence.features:
            synonyms = FEATURE_SYNONYMS.get(name, (name.replace("_", " "),))
            for synonym in synonyms:
                for match in re.finditer(
                        r"\b" + re.escape(synonym) + r"\b", text):
                    candidate = (match.end(), len(synonym), name)
                    if best is None or candidate > best:
                        best = candidate
        return best[2] if best else None

    def _claim_ok(self, cleaned_lower: str, token: _Token) -> bool:
        evidence = self.evidence
        clause, line, after = self._context(cleaned_lower, token)
        unit = token.unit
        if unit in _FORBIDDEN_UNITS:
            return False
        if re.search(r"probabilit|accuracy|certainty|sensitivity|"
                     r"specificity|category|dose", clause) or re.search(
                r"^\s*(?:%|percent)?\s*(?:probability|chance of|"
                r"of predictions correct)", after):
            return False
        binding = self._model_binding(cleaned_lower, token, clause, after)
        label_res = {
            "c_index": r"c-index|c-indices|c index|concordance",
            "hazard": r"hazard ratio|\bhr\b",
            "risk": r"risk score",
            "dice": r"dice",
            "percentile": r"percentile",
            "median": r"median",
        }
        nearest_label = None
        nearest_end = -1
        for kind, pattern in label_res.items():
            for match in re.finditer(pattern, line):
                if match.end() > nearest_end:
                    nearest_end, nearest_label = match.end(), kind
        after_percentile = bool(re.match(
            r"\s*(?:cohort\s+)?percentiles?\b", after))

        clause_label = None
        clause_end = -1
        for kind, pattern in label_res.items():
            for match in re.finditer(pattern, clause):
                if kind == "median" and clause[:match.start()].rstrip(
                        ).endswith(("vs.", "vs", "cohort")):
                    continue  # "hazard ratio vs. median" / "cohort median"
                if match.end() > clause_end:
                    clause_end, clause_label = match.end(), kind

        def label_is(kind: str) -> bool:
            if after_percentile:
                return False
            if clause_label is not None:
                return clause_label == kind
            return nearest_label == kind

        def model_value(attribute: str, kind: str) -> bool:
            if binding == "conflict":
                return False
            models = [evidence.model(binding)] if binding else [
                evidence.clinical, evidence.clinical_plus_imaging]
            return any(model is not None and _matches(
                token, getattr(model, attribute), kind) for model in models)

        def unit_ok(allowed: frozenset[str]) -> bool:
            return unit not in _KNOWN_UNITS or unit in allowed

        # Imputed/clipped counts: bound to the named model's flags.
        if re.search(r"imput|clipped|clipping", clause) or re.match(
                r"\s*(?:imputed|clipped)\b", after):
            attribute = "n_clipped" if (
                "clipp" in clause or re.match(r"\s*clipped\b", after)
            ) else "n_imputed"
            return model_value(attribute, "count")
        # Imaging percentile shift (percentage points, never percent).
        if re.search(r"\bshift\w*\b[^0-9.;]*$", clause) or \
                re.match(r"\s*percentage points", after):
            if token.is_percent or not unit_ok(frozenset(
                    {"percentile", "percentiles", "point", "points"})):
                return False
            expected = evidence.imaging_percentile_shift
            if expected is None:
                return False
            direction = re.search(
                r"\b(upward|up|increase\w*|rise\w*|higher|downward|down|"
                r"decrease\w*|drop\w*|lower)\b", clause + line[-60:])
            if direction and token.value >= 0:
                upward = direction.group(1) in (
                    "upward", "up", "higher") or direction.group(1).startswith(
                    ("increase", "rise"))
                if upward != (expected > 0):
                    return False
                return _matches(token, abs(expected), "shift")
            return _matches(token, expected, "shift")
        # C-index / hazard ratio / risk score: model-bound ratio fields.
        if label_is("c_index"):
            return unit_ok(frozenset()) and model_value("cv_c_index",
                                                        "c_index")
        if label_is("hazard") or \
                re.match(r"\s*(?:hazard ratio|\bhr\b)", after):
            if not unit_ok(frozenset()) or not model_value(
                    "hazard_ratio_vs_median", "hazard_ratio"):
                return False
            sentence = clause + after[:60]
            value = token.value
            if value > 1 and re.search(
                    r"protective|lower hazard|reduced risk", sentence):
                return False
            if value < 1 and re.search(
                    r"harmful|increased hazard|higher risk", sentence):
                return False
            return True
        if label_is("risk"):
            return unit_ok(frozenset()) and model_value("risk_score",
                                                        "risk_score")
        # Dice: evaluation median / IQR / this patient's segmentation Dice.
        if label_is("dice"):
            if re.search(r"\b(?:cases?|patients?)\b", after[:40]) and \
                    unit in ("case", "cases", "patient", "patients",
                              "validation", "evaluation"):
                return _matches(token, evidence.dice_eval_n, "count")
            if "iqr" in line:
                return _matches(token, evidence.dice_eval_iqr_low, "dice") \
                    or _matches(token, evidence.dice_eval_iqr_high, "dice")
            if "median" in clause or "median" in line[-60:]:
                return _matches(token, evidence.dice_eval_median, "dice")
            if evidence.dice_vs_provided_mask is not None:
                return _matches(token, evidence.dice_vs_provided_mask,
                                "dice") or _matches(
                    token, evidence.dice_eval_median, "dice")
            return _matches(token, evidence.dice_eval_median, "dice")
        # Counts with their own labels; scaffold constants live here only.
        if re.search(r"\b(?:cases?|patients?)\b", after[:40]) and unit in (
                "case", "cases", "patient", "patients", "validation",
                "evaluation"):
            if re.search(r"dice|segmentation|validation|evaluation", line):
                return _matches(token, evidence.dice_eval_n, "count")
            if re.search(r"cohort|training|case", line + after[:40]):
                return _matches(token, evidence.cohort_n, "cohort_n")
            return False
        if unit in ("event", "events") or re.search(
                r"\bevents?\s*:?\s*$", clause):
            return _matches(token, evidence.cohort_events, "cohort_events")
        if re.search(r"\bfeatures\b", after[:40]) and unit in (
                "feature", "features", "extracted", "radiomics"):
            return _matches(token, evidence.n_features, "count")
        if unit in ("slice", "slices") or re.search(
                r"\bslices\b", after[:30]):
            return _matches(token, evidence.ct_slices, "count")
        if unit in ("voxel", "voxels") or re.search(
                r"\bvoxels\b", after[:30]):
            return _matches(token, evidence.mask_voxels, "count")
        if re.search(r"\bcohort\s+(?:size|n)\b|\bn\s*=\s*$", clause) and \
                (unit not in _KNOWN_UNITS or unit in (
                    "case", "cases", "cohort")):
            return _matches(token, evidence.cohort_n, "cohort_n")
        stage_label = re.search(r"\b([tnm])-stage\s*:?\s*$", clause)
        if stage_label:
            expected_stage = {"t": evidence.t_stage, "n": evidence.n_stage,
                              "m": evidence.m_stage}[stage_label.group(1)]
            return expected_stage is not None and \
                token.value == float(expected_stage)
        # Age.
        if re.search(r"\bage\b", clause) or re.match(
                r"\s*[- ]year[- ]old|\s*years old", after):
            return unit_ok(frozenset({"year", "years"})) and _matches(
                token, evidence.age, "age")
        if unit in ("year", "years"):
            return False
        # Segmentation volumes / radius before generic tumor volume.
        if "stopping radius" in clause or "stopping radius" in line[-60:]:
            return _matches(token, evidence.stopping_radius_mm, "feature")
        if "volume" in clause and re.search(
                r"auto|automatic|provided mask|chosen", clause):
            expected = evidence.auto_volume_cm3
            if "provided" in clause:
                expected = evidence.provided_mask_volume_cm3
            elif "chosen" in clause:
                expected = evidence.chosen_volume_cm3
            return unit_ok(frozenset({"cm3"})) and _matches(
                token, expected, "feature")
        if "median hu" in clause:
            return _matches(token, evidence.median_hu_in_mask, "feature")
        # Percentiles: feature-bound, model-bound, or generic.
        is_percentile = unit in ("percentile", "percentiles") or \
            "percentile" in clause or bool(
                re.match(r"\s*(?:cohort\s+)?percentiles?\b", after))
        if is_percentile:
            if token.is_percent or not unit_ok(frozenset(
                    {"percentile", "percentiles", "point", "points"})):
                return False
            feature_in_clause = self._feature_mention(clause)
            feature_in_line = self._feature_mention(line)
            section = self._section_at(token.start)
            if feature_in_clause and not re.search(
                    r"risk|model|cox", clause):
                feature = evidence.features[feature_in_clause]
                return self._percentile_direction_ok(
                    token, clause + after[:60]) and _matches(
                    token, feature.cohort_percentile, "percentile")
            if feature_in_line and ("case summary" in section or
                                    "cohort percentile" in clause) and \
                    not re.search(r"risk|model|cox|clinical", clause):
                feature = evidence.features[feature_in_line]
                return _matches(token, feature.cohort_percentile,
                                "percentile")
            if binding is not None:
                return self._percentile_direction_ok(
                    token, clause + after[:60]) and model_value(
                    "cohort_percentile", "percentile")
            generic = model_value("cohort_percentile", "percentile") or any(
                _matches(token, feature.cohort_percentile, "percentile")
                for feature in evidence.features.values())
            return generic and self._percentile_direction_ok(
                token, clause + after[:60])
        # Named imaging feature value or cohort median.
        feature_name = self._feature_mention(clause) or \
            self._feature_mention(line)
        if feature_name is None:
            feature_name = self._feature_mention(after[:50])
        if feature_name is not None:
            feature = evidence.features[feature_name]
            allowed = frozenset()
            if feature_name == "shape_volume_cm3":
                allowed = frozenset({"cm3"})
            elif feature_name == "shape_max_diameter_mm":
                allowed = frozenset({"mm"})
            elif feature_name in ("fo_mean", "fo_std"):
                allowed = frozenset({"hu"})
            if not unit_ok(allowed):
                return False
            kind = "fraction_feature" if feature_name in FRACTION_FEATURES \
                else "feature_ratio" if feature_name in (
                    "shape_sphericity_proxy", "glcm_homogeneity_mean") \
                else "feature"
            if "median" in clause:
                return _matches(token, feature.cohort_median, kind)
            return _matches(token, feature.value, kind)
        return False

    @staticmethod
    def _percentile_direction_ok(token: _Token, sentence: str) -> bool:
        if token.value >= 75 and re.search(
                r"lowest[- ]risk|low[- ]risk|among the lowest|"
                r"below[- ]average risk", sentence):
            return False
        if token.value <= 25 and re.search(
                r"highest[- ]risk|high[- ]risk|among the highest|"
                r"above[- ]average risk", sentence):
            return False
        return True

    def validate(self, completed_tools: list[str],
                 required_tools: tuple[str, ...]) -> list[dict]:
        missing = [name for name in required_tools
                   if name not in completed_tools]
        if missing:
            self._add("missing_required_tools", missing_tools=missing)
        if not self.raw.strip():
            self._add("empty_final_report")
            return self.reasons
        if len(self.raw) > MAX_REPORT_CHARS or \
                len(self.raw.split()) > MAX_REPORT_WORDS:
            self._add("report_too_long",
                      words=len(self.raw.split()),
                      max_words=MAX_REPORT_WORDS)
        spans = self._check_format()
        # Required caveats copied verbatim from the generate_report
        # scaffold are code-supplied constants, not model numeric claims.
        # Paraphrased caveat numbers remain subject to label binding.
        verbatim = list(self.evidence.scaffold_caveats)
        if self.evidence.input_quality_disclosure:
            verbatim.append(self.evidence.input_quality_disclosure)
        for caveat in verbatim:
            start = 0
            while True:
                index = self.cleaned.find(caveat, start)
                if index < 0:
                    break
                spans.append((index, index + len(caveat)))
                start = index + len(caveat)
        spans += self._check_patient_mentions()
        spans += self._check_stage()
        self._check_structure()
        survival_spans = self._check_qualitative()
        cleaned = _blank(self.cleaned, spans)
        cleaned_lower = cleaned.lower()
        tokens = [token for token in self._tokens(cleaned)
                  if not any(start <= token.start < end
                             for start, end in survival_spans)]
        if not tokens:
            self._add("no_numeric_claims")
        unsupported = [token.text for token in tokens
                       if not self._claim_ok(cleaned_lower, token)]
        if unsupported:
            self._add("ungrounded_numbers", numbers=unsupported[:10])
        return self.reasons


def validate_report(text: str, evidence: EvidenceRecord,
                    completed_tools: list[str],
                    required_tools: tuple[str, ...]) -> list[dict]:
    """Rejection reasons for a candidate narrative; [] means accept."""
    return _Validator(text, evidence).validate(completed_tools,
                                               required_tools)


# -- deterministic authoritative report --------------------------------------
def _fmt(value: float | None, decimals: int) -> str | None:
    if value is None:
        return None
    return f"{value:.{decimals}f}"


def build_deterministic_report(
        evidence: EvidenceRecord,
        rejection_codes: list[str] | None = None) -> str:
    """Assemble the authoritative report in code from evidence.

    This is the default output (Patch G): template/slots only, clearly
    labelled deterministic and not model-written. Every number is
    copied from a named evidence field with its label, mandatory
    caveats (:data:`MANDATORY_CAVEATS`) and the input-quality
    disclosure are emitted by code regardless of scaffold or prompt,
    and the result passes :func:`validate_report` by construction;
    the agent verifies that before returning it and fails closed if
    it does not. ``rejection_codes`` is set only when optional model
    commentary was enabled and rejected, in which case the commentary
    is omitted and the rejection is disclosed here.
    """
    if rejection_codes:
        provenance = (
            "Optional model commentary was rejected by code validation ("
            + ", ".join(rejection_codes)
            + ") and is omitted; this report was assembled in code "
            "directly from tool outputs and was not written by the model.")
    else:
        provenance = (
            "This report was assembled in code directly from tool "
            "outputs and was not written by the model. Any model "
            "commentary, if separately enabled, is non-authoritative "
            "research commentary and does not replace this report.")
    lines = [
        f"# Prognostic report: {evidence.patient_id}",
        "",
        "> **Deterministic evidence report (authoritative).** "
        + provenance,
        "",
        "## Case summary",
    ]
    case_bits = []
    if evidence.age is not None:
        case_bits.append(f"age {_fmt(evidence.age, 1)} years")
    if evidence.gender:
        case_bits.append(evidence.gender)
    if evidence.histology:
        case_bits.append(f"histology {evidence.histology}")
    stage = " ".join(
        f"{letter}{value}" for letter, value in (
            ("T", evidence.t_stage), ("N", evidence.n_stage),
            ("M", evidence.m_stage)) if value)
    if stage:
        overall = f" (overall stage {evidence.overall_stage})" \
            if evidence.overall_stage else ""
        case_bits.append(f"stage {stage}{overall}")
    if evidence.m_stage_status == "missing_imputed":
        # Explicitly not M0, even though the imputed model input is
        # numerically the M0 input (Patch F).
        case_bits.append("M stage missing (not M0; model input imputed)")
    if case_bits:
        lines.append("- Patient " + evidence.patient_id + ": "
                     + ", ".join(case_bits) + ".")
    if evidence.n_features is not None:
        lines.append(f"- Imaging features extracted: "
                     f"{_fmt(evidence.n_features, 0)} features.")
    for name in FEATURE_SYNONYMS:
        feature = evidence.features.get(name)
        if feature is None or feature.value is None:
            continue
        label = FEATURE_SYNONYMS[name][0]
        parts = [f"value {_fmt(feature.value, 4)}"]
        if feature.cohort_percentile is not None:
            parts.append("cohort percentile "
                         + str(_fmt(feature.cohort_percentile, 1)))
        if feature.cohort_median is not None:
            parts.append(f"cohort median {_fmt(feature.cohort_median, 4)}")
        lines.append(f"- {label}: " + "; ".join(parts) + ".")
    if evidence.dice_vs_provided_mask is not None:
        lines.append("- Segmentation Dice vs provided mask: "
                     f"{_fmt(evidence.dice_vs_provided_mask, 4)}.")

    lines += ["", "## Cox risk score interpretation"]
    if evidence.cohort_n is not None:
        events = f" ({_fmt(evidence.cohort_events, 0)} events)" \
            if evidence.cohort_events is not None else ""
        lines.append(f"Ridge-Cox models were trained on the "
                     f"{_fmt(evidence.cohort_n, 0)}-case cohort{events}.")
    for label, model in (("Clinical-only model", evidence.clinical),
                         ("Clinical+imaging model",
                          evidence.clinical_plus_imaging)):
        parts = []
        if model.risk_score is not None:
            parts.append(f"risk score {_fmt(model.risk_score, 4)}")
        if model.cohort_percentile is not None:
            parts.append("cohort percentile "
                         + str(_fmt(model.cohort_percentile, 1)))
        if model.hazard_ratio_vs_median is not None:
            parts.append("hazard ratio vs cohort median "
                         + str(_fmt(model.hazard_ratio_vs_median, 3)))
        if model.cv_c_index is not None:
            parts.append(f"C-index {_fmt(model.cv_c_index, 3)}")
        if parts:
            lines.append(f"- {label}: " + "; ".join(parts) + ".")

    lines += ["", "## Imaging score relative to the clinical-only model"]
    if evidence.imaging_percentile_shift is not None:
        lines.append(
            "- Imaging percentile shift: "
            f"{evidence.imaging_percentile_shift:+.1f} percentage points "
            f"(from the clinical-only cohort percentile "
            f"{_fmt(evidence.clinical.cohort_percentile, 1)} to the "
            f"clinical+imaging cohort percentile "
            f"{_fmt(evidence.clinical_plus_imaging.cohort_percentile, 1)}).")
    lines.append(
        "- The shift is a change in cohort rank between two models, not a "
        "change in any individual outcome.")

    lines += [
        "",
        "## Implications for clinical trial design",
        "- A prognostic score of this kind can be considered for "
        "stratification or covariate adjustment in trial design, with the "
        "modest discrimination below kept in view.",
        "- Sample-size figures from prognostic adjustment are "
        "conditional simulation estimates, not demonstrated savings.",
        "",
        "## Limitations",
    ]
    c_bits = []
    if evidence.clinical.cv_c_index is not None:
        c_bits.append("clinical-only C-index "
                      + str(_fmt(evidence.clinical.cv_c_index, 3)))
    if evidence.clinical_plus_imaging.cv_c_index is not None:
        c_bits.append("clinical+imaging C-index " + str(
            _fmt(evidence.clinical_plus_imaging.cv_c_index, 3)))
    if c_bits:
        lines.append("- Cross-validated " + ", ".join(c_bits) + ".")
    # Mandatory caveats and the input-quality disclosure are emitted
    # by code here, unconditionally: they do not depend on the
    # generate_report scaffold, a prompt, or model compliance. The
    # scorer disclosure is verbatim when present (Patch F); its
    # absence is itself disclosed rather than silently omitted.
    for caveat in MANDATORY_CAVEATS:
        lines.append("- " + caveat)
    if evidence.input_quality_disclosure:
        lines.append("- Input quality disclosure: "
                     + evidence.input_quality_disclosure)
    else:
        lines.append(
            "- Input quality disclosure: unavailable from tool "
            "outputs; imputed/clipped status and M-stage status are "
            "unverified and must not be assumed observed.")
    # Scaffold caveats are code-supplied constants too, but every
    # theme they cover is already stated above in mandatory form;
    # repeating them verbatim (with their scaffold numbers) pushed
    # the report over the word cap once the full input-quality
    # disclosure is included, so only non-duplicative scaffold
    # caveats are appended.
    covered = (
        "input quality disclosure", "custom extraction",
        "historical fold-mean", "external locked-model",
        "the locked model was fit", "c-index is not",
        "research demo on public data",
        "if segment_tumor_auto was called",
    )
    for caveat in evidence.scaffold_caveats:
        if evidence.input_quality_disclosure and \
                evidence.input_quality_disclosure in caveat:
            continue
        if caveat.lower().startswith(covered):
            continue
        lines.append("- " + caveat + ".")
    if evidence.dice_eval_median is not None:
        cases = f" on {_fmt(evidence.dice_eval_n, 0)} cases" \
            if evidence.dice_eval_n is not None else ""
        lines.append(
            "- Segmentation QC, if run, is a semi-automatic classical "
            "baseline (reference-mask-derived seed point), "
            "tuned-on-sample median Dice "
            f"{_fmt(evidence.dice_eval_median, 3)}{cases}, not a clinical "
            "contour.")
    return "\n".join(lines) + "\n"


def build_fallback_report(evidence: EvidenceRecord,
                          rejection_codes: list[str]) -> str:
    """Backward-compatible alias: the deterministic report, with the
    commentary-rejection disclosure. There is no separate fallback
    authority; this is the same authoritative report."""
    return build_deterministic_report(evidence, rejection_codes)
