"""Run configuration and its stable hash (FR-1).

A run is one (model setup, task, language) cell. Its ID is a hash of the canonical JSON of the
fields that can change results. Fields that cannot affect a given cell (the seed of an FP16 run,
the eviction budget of a full cache) are dropped before hashing, so equivalent configs share
one ID and one results folder.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from whopays.languages import CODES

# Bump when canonicalisation or field semantics change; this deliberately orphans old run IDs.
SCHEMA_VERSION = 1
DEFAULT_DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"
ALLOWED_BITS = {2, 3, 4, 8}

# w4_gptqmodel: real GPTQModel quantization on our calibration windows (FR-3 reference only).
Weight = Literal["fp16", "w8_rtn", "w4_gptq", "w3_gptq", "bitmap", "prequant", "w4_gptqmodel"]
# "multi": equal windows over the 11 languages. A language code: all windows from that language
# ("en" is the original English-only set; the others serve the ParityQuant v2 controllability
# gate, DECISIONS 2026-11-18). Adding codes leaves existing run IDs unchanged.
Calib = Literal["none", "multi", "en", "de", "fr", "es", "ru", "zh", "ja", "th", "bn", "sw", "te"]
# GPTQ calibration data (quant/calibration.py). The legacy source is dropped from the canonical
# form, so runs made before this field existed keep their IDs.
CalibSource = Literal["wikipedia_128x2048", "flores_dev_sentences"]
LEGACY_CALIB_SOURCE = "flores_dev_sentences"
# How GPTQ combines multilingual calibration (parityquant.langgptq). "pooled": one Hessian over
# all windows, as in every run before 2026-12-24. "energy": per-language Hessians rescaled to
# equal output energy, then averaged. "minimax": starting from "energy", reweight languages in
# each layer towards the one with the largest relative output error. "minimax_tokens": the same
# steps, but the error is multiplied by the language's tokens per sentence. "token_share" and
# "fixed_mean": "energy" with the same unequal weights in every layer (H5's rivals; tenth
# preregistration amendment), proportional to tokens per sentence or to FIXED_MEAN.
CalibMix = Literal["pooled", "energy", "minimax", "minimax_tokens", "token_share", "fixed_mean"]
# Mean Qwen2.5 tokens of FLORES devtest sentences 0-499, which no evaluation uses (logged rows).
TOKENS_PER_SENTENCE = {"en": 27.84, "de": 43.28, "fr": 43.68, "es": 42.25, "ru": 49.53,
                       "zh": 28.96, "ja": 39.46, "th": 70.87, "bn": 139.24, "sw": 53.34,
                       "te": 190.14}
# The same sentences in models whose tokenizer differs. Qwen3 has Qwen2.5's counts exactly.
PHI4_MINI = "microsoft/Phi-4-mini-instruct"
MODEL_TOKENS = {PHI4_MINI: {"en": 27.01, "de": 35.65, "fr": 36.90, "es": 35.72, "ru": 39.10,
                            "zh": 34.22, "ja": 44.85, "th": 53.03, "bn": 45.91, "sw": 40.07,
                            "te": 51.27}}
# Mean layer weights of minimax_tokens at seeds 3-5 (mechanism_runs_weights.csv)
FIXED_MEAN = {"en": .0279, "de": .0424, "fr": .0429, "es": .0388, "ru": .0412, "zh": .0275,
              "ja": .0364, "th": .0997, "bn": .2800, "sw": .0304, "te": .3328}
_MINIMAX = {"steps": 3, "eta": 1.0, "anchor": 0.1, "normalize": True}
MIX_RECIPES = {"energy": {"steps": 0, "normalize": True}, "minimax": _MINIMAX,
               "minimax_tokens": {**_MINIMAX, "language_scale": TOKENS_PER_SENTENCE},
               "token_share": {"steps": 0, "normalize": True,
                               "language_weights": TOKENS_PER_SENTENCE},
               "fixed_mean": {"steps": 0, "normalize": True, "language_weights": FIXED_MEAN}}


def mix_recipe(mix: str, model: str) -> dict:
    """Keyword arguments of `minimax_quantize` for a `calib_mix`, with the model's own token
    counts. The fixed mixes were set for Qwen2.5's tokenizer only."""
    recipe = MIX_RECIPES[mix]
    if model not in MODEL_TOKENS:
        return recipe
    if "language_weights" in recipe:
        raise ValueError(f"calib_mix={mix} is not defined for {model}")
    return {**recipe, "language_scale": MODEL_TOKENS[model]} if "language_scale" in recipe \
        else recipe


KVPolicy = Literal["full", "quant4", "evict", "evict_share"]
Task = Literal["belebele", "mgsm", "flores_nll"]

# Version of the w4_gptqmodel recipe (replicate.GPTQMODEL_CONFIG plus load dtype). Recipe 1
# (bf16, v1 asymmetric zeros, 2026-11-07) is dropped from the canonical form, so its runs keep
# their IDs as a record; recipe 2 (FP16, gptq_v2) gets new ones.
GPTQMODEL_RECIPE = 2
# 4-bit KV cache recipe. 1: HQQ axis 0 (hqq's default; groups strided across heads, tokens and
# batch rows). 2: HQQ axis 1, per-token groups of 64 inside one head vector, as transformers
# recommends for HQQ (DECISIONS 2026-11-13; that entry wrongly called it KIVI's setting).
# 3: KIVI as published, keys per channel and values per token in groups of 32, FP16 residual of
# 128 tokens, quantize once (kv.policies; DECISIONS 2026-11-14). Recipe 2 collapsed MGSM on
# Qwen2.5 (RUN_LOG 17). No recipe-1 or recipe-2 audit result was ever logged.
KV_QUANT_RECIPE = 3
CALIBRATED: set[str] = {"w4_gptq", "w3_gptq", "bitmap", "w4_gptqmodel"}
GROUPED: set[str] = {"w8_rtn", "w4_gptq", "w3_gptq", "bitmap", "w4_gptqmodel"}
# Execution details: never part of the hash, so a smaller batch on a smaller GPU resumes the run.
EXEC_FIELDS = {"batch_size", "tag"}


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    task: Task
    lang: str

    weight: Weight = "fp16"
    group_size: int = Field(128, gt=0)
    calib: Calib = "none"
    calib_source: CalibSource = "wikipedia_128x2048"
    calib_mix: CalibMix = "pooled"
    act_order: bool = False  # GPTQ rounds large-input columns first, with static groups
    seed: int = Field(0, ge=0)
    bitmap: dict[str, int] | None = None  # layer name -> bits, for weight="bitmap"
    budget: float | None = None  # average bits the bitmap was solved for (provenance)

    kv: KVPolicy = "full"
    kv_budget: int = Field(256, gt=0)

    spec: bool = False
    draft_model: str | None = None
    spec_k: int = Field(4, gt=0)

    limit: int | None = Field(None, ge=1)  # first N items only (smoke tests)
    # FLORES: skip the first N devtest items by item ID (the probe's sentences; sixth amendment)
    offset: int = Field(0, ge=0)
    # FLORES sentences to score. "dev" is for H5 only (tenth amendment); "devtest" is dropped
    # from the canonical form, so every earlier run keeps its ID.
    flores_split: Literal["devtest", "dev"] = "devtest"

    # Belebele with padded single-pass batches instead of one two-pass item at a time. Batch shape
    # moves FP16 scores slightly, so it is hashed; False is dropped and keeps older run IDs.
    batched_scoring: bool = False

    # MGSM speed runs: plain and speculative decoding both use decoding.speculative.generate, so
    # their times differ by the method and not by the generation loop. False is dropped.
    timing: bool = False

    batch_size: int = Field(8, gt=0)
    tag: str = ""

    @field_validator("lang")
    @classmethod
    def _known_lang(cls, v: str) -> str:
        if v not in CODES:
            raise ValueError(f"unknown language {v!r}; expected one of {CODES}")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> RunConfig:
        if self.weight in CALIBRATED and self.calib == "none":
            raise ValueError(f"weight={self.weight} needs calib='multi' or a language code")
        if self.weight not in CALIBRATED and self.calib != "none":
            raise ValueError(f"weight={self.weight} takes no calibration set")
        own_gptq = self.weight in ("w4_gptq", "w3_gptq", "bitmap")
        if self.act_order and not own_gptq:
            raise ValueError(f"act_order does not apply to weight={self.weight}")
        if self.calib_mix != "pooled" and not (
                own_gptq and self.calib == "multi" and self.calib_source != LEGACY_CALIB_SOURCE):
            raise ValueError("calib_mix needs our GPTQ with calib='multi' on Wikipedia windows")
        if (self.weight == "bitmap") != (self.bitmap is not None):
            raise ValueError("bitmap is required for weight='bitmap' and only allowed there")
        if self.bitmap and not set(self.bitmap.values()) <= ALLOWED_BITS:
            raise ValueError(f"bitmap bits must be in {sorted(ALLOWED_BITS)}")
        if self.kv == "evict_share" and self.task != "belebele":
            raise ValueError("kv='evict_share' is defined for belebele only")
        if self.offset and self.task != "flores_nll":
            raise ValueError("offset applies to flores_nll only")
        if self.flores_split != "devtest" and self.task != "flores_nll":
            raise ValueError("flores_split applies to flores_nll only")
        if self.batched_scoring and (self.task != "belebele" or self.kv != "full" or self.spec):
            raise ValueError("batched_scoring needs task='belebele', kv='full' and no speculation")
        if self.timing and (self.task != "mgsm" or self.batch_size != 1):
            raise ValueError("timing needs task='mgsm' and batch_size=1")
        if (self.spec or self.timing) and self.draft_model is None:
            object.__setattr__(self, "draft_model", DEFAULT_DRAFT)
        return self

    def canonical(self) -> dict[str, Any]:
        """Fields that can change this cell's results, with irrelevant ones removed."""
        d = self.model_dump(mode="json", exclude=EXEC_FIELDS)
        d["schema_version"] = SCHEMA_VERSION
        if self.weight not in GROUPED:
            del d["group_size"]
        if self.weight not in CALIBRATED:
            del d["seed"]
        if self.weight not in CALIBRATED or self.calib_source == LEGACY_CALIB_SOURCE:
            del d["calib_source"]
        if not self.act_order:
            del d["act_order"]
        if self.calib_mix == "pooled":
            del d["calib_mix"]
        else:
            d["mix_recipe"] = mix_recipe(self.calib_mix, self.model)
        if self.weight == "w4_gptqmodel" and GPTQMODEL_RECIPE > 1:
            d["gptqmodel_recipe"] = GPTQMODEL_RECIPE
        if self.weight != "bitmap":
            del d["bitmap"], d["budget"]
        if self.kv not in ("evict", "evict_share"):
            del d["kv_budget"]
        if self.kv == "quant4":
            d["kv_recipe"] = KV_QUANT_RECIPE
        if not self.spec:
            del d["draft_model"], d["spec_k"]
        if not self.offset:
            del d["offset"]
        if self.flores_split == "devtest":
            del d["flores_split"]
        if not self.batched_scoring:
            del d["batched_scoring"]
        if not self.timing:
            del d["timing"]
        return d

    @property
    def run_id(self) -> str:
        return stable_hash(self.canonical())

    def model_key(self) -> str:
        """Identity of the loaded weights (plus draft), shared across tasks, languages, KV."""
        d = self.canonical()
        if self.timing:  # draft-on and draft-off runs share one loaded model (loader.load)
            d["draft_model"] = self.draft_model
        keep = {"schema_version", "model", "weight", "group_size", "calib", "calib_source",
                "seed", "bitmap", "draft_model", "gptqmodel_recipe", "act_order", "calib_mix",
                "mix_recipe"}
        return stable_hash({k: v for k, v in d.items() if k in keep})

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=True, allow_unicode=True)

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        return cls(**yaml.safe_load(Path(path).read_text()))


def _normalise(obj: Any) -> Any:
    """Make numbers compare by value: 4.0 -> 4, 0.30000000000000004 -> 0.3."""
    if isinstance(obj, dict):
        return {str(k): _normalise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalise(v) for v in obj]
    if isinstance(obj, float):
        obj = float(f"{obj:.12g}")
        return int(obj) if obj.is_integer() else obj
    return obj


def canonical_json(obj: Any) -> str:
    return json.dumps(_normalise(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def stable_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()[:12]


def load_jobs(source: str | Path | Iterable[RunConfig | dict]) -> list[RunConfig]:
    """Load a job list from YAML (`defaults:` + `jobs:`) or from configs / dicts.

    In YAML, `lang` may be a list or `all`, which expands to one job per language.
    """
    if isinstance(source, (str, Path)):
        doc = yaml.safe_load(Path(source).read_text())
        defaults, entries = doc.get("defaults", {}), doc["jobs"]
    else:
        defaults, entries = {}, list(source)
    jobs: list[RunConfig] = []
    for entry in entries:
        if isinstance(entry, RunConfig):
            jobs.append(entry)
            continue
        merged = {**defaults, **entry}
        langs = merged.pop("lang")
        langs = list(CODES) if langs == "all" else langs if isinstance(langs, list) else [langs]
        jobs.extend(RunConfig(**merged, lang=lang) for lang in langs)
    return jobs
