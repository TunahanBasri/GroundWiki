#!/usr/bin/env python3
"""
GroundWiki v1.0.0 — Reference Synaptic Graph Compiler & Runtime Engine
======================================================================
Implements closed-form relational graph diffusion:
    S_raw = (I - alpha * A_tilde)^(-1)
with capped row-normalization so spectral radius rho(alpha * A_tilde) <= alpha < 1
is strictly guaranteed while preserving weak acquaintance ties.

License: MIT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SPEC_VERSION = "1.0.0"


def validate_wiki_source(data: dict[str, Any]) -> None:
    """Validate structural invariants of a human-authored .wiki.json document."""
    for req in ("meta_5w1h", "entities", "links"):
        if req not in data:
            raise ValueError(f"Missing required top-level key: '{req}'")

    entities = data["entities"]
    if not isinstance(entities, dict) or not entities:
        raise ValueError("'entities' must be a non-empty object.")

    for eid, ent in entities.items():
        if not ent.get("triggers"):
            raise ValueError(f"Entity '{eid}' must define at least one trigger string.")

    for idx, link in enumerate(data["links"]):
        src = link.get("from")
        dst = link.get("to")
        if src not in entities:
            raise ValueError(f"Link #{idx} references unknown source entity: '{src}'")
        if dst not in entities:
            raise ValueError(f"Link #{idx} references unknown target entity: '{dst}'")
        strength = float(link.get("strength", 0.0))
        if not (0.0 <= strength <= 1.0):
            raise ValueError(f"Link #{idx} ({src} -> {dst}) strength {strength} outside [0.0, 1.0].")


def compile_wiki(source: dict[str, Any], alpha: float = 0.50) -> dict[str, Any]:
    """
    Compile a .wiki.json specification into a closed-form .gwiki.json tensor bundle.

    Mathematical Formulation:
        A_tilde[i, :] = A[i, :] / max(1.0, sum_j A[i, j])
        S_raw = (I - alpha * A_tilde)^(-1)
        S[i, :] = S_raw[i, :] / S_raw[i, i]
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"Diffusion factor alpha must be in (0, 1), got {alpha}.")

    validate_wiki_source(source)

    entities: dict[str, Any] = source["entities"]
    entity_index = list(entities.keys())
    id_to_idx = {eid: i for i, eid in enumerate(entity_index)}
    n = len(entity_index)

    # 1. Build directed adjacency matrix A (zero self-loops prior to inversion)
    adj = np.zeros((n, n), dtype=np.float64)
    relational_rules: dict[str, dict[str, Any]] = {}

    for link in source.get("links", []):
        i = id_to_idx[link["from"]]
        j = id_to_idx[link["to"]]
        if i != j:
            adj[i, j] = max(adj[i, j], float(link["strength"]))

        rule_entry: dict[str, Any] = {"type": link["type"]}
        for opt_key in ("tr_pronoun", "fr_pronoun", "de_pronoun", "string_color", "honorific"):
            if opt_key in link:
                rule_entry[opt_key] = link[opt_key]
        relational_rules[f"{i}->{j}"] = rule_entry

    # 2. Capped row-normalization: guarantees spectral radius <= alpha < 1
    #    without inflating isolated weak ties (e.g. strength=0.05 stranger links).
    row_sums = adj.sum(axis=1, keepdims=True)
    denominators = np.maximum(1.0, row_sums)
    adj_tilde = adj / denominators

    # 3. Closed-form synaptic diffusion: S_raw = (I - alpha * A_tilde)^(-1)
    identity = np.eye(n, dtype=np.float64)
    s_raw = np.linalg.inv(identity - alpha * adj_tilde)

    # 4. Self-affinity normalization (diagonal = 1.0) & FP16 quantization rounding
    diag = np.diag(s_raw).reshape(-1, 1)
    s_norm = s_raw / np.maximum(diag, 1e-9)
    s_f16 = np.round(s_norm.astype(np.float16).astype(np.float64), 4)

    # 5. Collect surface triggers, genders, and ASR hotwords
    triggers_map: dict[str, int] = {}
    hotwords_seen: list[str] = []
    entity_genders: list[str] = []

    for idx, eid in enumerate(entity_index):
        ent = entities[eid]
        entity_genders.append(str(ent.get("gender", "unknown")))
        for trig in ent.get("triggers", []):
            triggers_map[trig] = idx
        for hw in ent.get("hotwords", []):
            if hw not in hotwords_seen:
                hotwords_seen.append(hw)

    for loc in source.get("locations", {}).values():
        en_loc = loc.get("translations", {}).get("en")
        if en_loc and en_loc not in hotwords_seen:
            hotwords_seen.append(en_loc)

    meta_src = source["meta_5w1h"]
    meta_out = {
        "title": meta_src["title"],
        "source_lang": meta_src["source_lang"],
        "event": meta_src.get("what_event", ""),
        "era": meta_src.get("when_era", ""),
        "default_location": meta_src.get("where_default", ""),
        "tone": meta_src.get("how_tone", ""),
    }

    compiled: dict[str, Any] = {
        "$schema": "../schemas/v1/compiled.schema.json",
        "version": SPEC_VERSION,
        "alpha": alpha,
        "meta": meta_out,
        "entity_index": entity_index,
        "entity_genders": entity_genders,
        "triggers": triggers_map,
        "synaptic_matrix_f16": s_f16.tolist(),
        "hotwords": hotwords_seen,
        "locations": source.get("locations", {}),
        "relational_rules": relational_rules,
        "glossary": source.get("glossary", {}),
    }
    return compiled


class GroundWikiEngine:
    """
    Zero-traversal SIMD scene context accumulator over a compiled .gwiki.json bundle.
    """

    def __init__(self, bundle: dict[str, Any], decay: float = 0.70):
        self.bundle = bundle
        self.entity_index: list[str] = bundle["entity_index"]
        self.entity_genders: list[str] = bundle["entity_genders"]
        self.triggers: dict[str, int] = bundle["triggers"]
        self.relational_rules: dict[str, dict[str, Any]] = bundle.get("relational_rules", {})
        self.W = np.asarray(bundle["synaptic_matrix_f16"], dtype=np.float32)
        self.scene_vec = np.zeros(self.W.shape[0], dtype=np.float32)
        self.decay = float(decay)

    @classmethod
    def from_file(cls, path: str | Path, decay: float = 0.70) -> "GroundWikiEngine":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data, decay=decay)

    def detect_entities(self, text: str) -> list[int]:
        """Match surface triggers inside an utterance and return unique entity indices."""
        matched: list[int] = []
        for surface, idx in self.triggers.items():
            if surface in text and idx not in matched:
                matched.append(idx)
        return matched

    def step(self, active_indices: list[int], top_k: int = 3) -> list[int]:
        """Update active scene spotlight vector via direct row accumulation."""
        self.scene_vec *= self.decay
        for idx in active_indices:
            if 0 <= idx < self.W.shape[0]:
                self.scene_vec += self.W[idx]

        k = min(top_k, self.W.shape[0])
        if k <= 0:
            return []
        part = np.argpartition(self.scene_vec, -k)[-k:]
        ordered = part[np.argsort(self.scene_vec[part])[::-1]]
        return [int(i) for i in ordered if self.scene_vec[i] > 0.0]

    def dominant_gender(self, exclude_indices: list[int] | None = None) -> str:
        """Infer dominant active character gender for spoken homophone pronouns (e.g., 'tā')."""
        excluded = set(exclude_indices or [])
        order = np.argsort(self.scene_vec)[::-1]
        for idx in order:
            if self.scene_vec[idx] <= 0.0:
                break
            if int(idx) not in excluded:
                gender = self.entity_genders[int(idx)]
                if gender in ("male", "female"):
                    return gender
        return "unknown"

    def resolve_relation(self, speaker_id: str, listener_id: str) -> dict[str, Any]:
        """Retrieve pre-compiled pronoun/honorific rule for directed pair (speaker -> listener)."""
        try:
            i = self.entity_index.index(speaker_id)
            j = self.entity_index.index(listener_id)
        except ValueError:
            return {}
        return self.relational_rules.get(f"{i}->{j}", {})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gwiki",
        description="GroundWiki v1.0.0 — Open 5W1H Context Graph Reference Compiler",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_compile = sub.add_parser("compile", help="Compile a .wiki.json file into a .gwiki.json bundle")
    p_compile.add_argument("input", type=Path, help="Input .wiki.json path")
    p_compile.add_argument("-o", "--output", type=Path, required=True, help="Output .gwiki.json path")
    p_compile.add_argument("--alpha", type=float, default=0.50, help="Synaptic diffusion factor in (0, 1)")

    p_inspect = sub.add_parser("inspect", help="Display compiled synaptic matrix and active rules")
    p_inspect.add_argument("bundle", type=Path, help="Compiled .gwiki.json path")

    args = parser.parse_args(argv)

    if args.command == "compile":
        src_data = json.loads(args.input.read_text(encoding="utf-8"))
        compiled = compile_wiki(src_data, alpha=args.alpha)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(compiled, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[GroundWiki] Compiled {len(compiled['entity_index'])} entities -> {args.output}")
        return 0

    if args.command == "inspect":
        bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
        print(f"Title   : {bundle['meta']['title']} (v{bundle['version']}, alpha={bundle['alpha']})")
        print(f"Entities: {bundle['entity_index']}")
        print("Synaptic Matrix (FP16):")
        for eid, row in zip(bundle["entity_index"], bundle["synaptic_matrix_f16"]):
            formatted = ", ".join(f"{v:0.4f}" for v in row)
            print(f"  {eid:<16} [{formatted}]")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
