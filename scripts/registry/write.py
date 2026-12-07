"""Merge a crawl into the committed registry and write or check it."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from registry import card_parse
from registry.card_parse import _files_of, lid_entries
from registry.check import _hub_revisions, check_offline
from registry import hub
from registry.labels import complete_native_codes
from registry import tables
from registry.tables import (HUMAN_OWNED_KEYS, RULE_BASED_MODELS, SkipRepo,
                             UNREDISTRIBUTABLE, WITHDRAWN,
                             _KNOWN_ARCH_MISMATCH,
                             _KNOWN_UNRESOLVED_GROUP_MODELS,
                             _UNSUPPORTED_TOKENIZATION,
                             _assert_generated_keys_declared)


# ---------------------------------------------------------------------------
# Merge + write
# ---------------------------------------------------------------------------

_MISSING = object()


def merge_preserving(existing: Dict[str, dict],
                     generated: Dict[str, dict],
                     ) -> Tuple[Dict[str, dict],
                                Dict[str, Dict[str, object]]]:
    """Merge a fresh crawl into the committed registry without losing curation.

    The rule is positive: this script owns :data:`GENERATED_KEYS` and nothing
    else. A generated key is written (or dropped, if the generator stopped
    emitting it); every other key in the committed entry is carried across
    untouched, whether or not anyone remembered to name it. Keys in
    :data:`HUMAN_OWNED_KEYS` win even against a competing generated value -
    that is the ``notes`` case, where the generator writes a default sentence
    and the committed text may carry a measured caveat.

    Returns ``(merged, overruled)``. ``overruled`` maps ``model_id -> {key:
    the value the generator wanted}`` for every field where the committed
    value won. It is committed to ``model_index/overruled.json``, which is
    what keeps a curated field from freezing the entry: the merged registry
    text no longer changes when an upstream card is rewritten, but that file
    does, so the rewrite still lands in front of a reviewer as drift.
    """
    merged: Dict[str, dict] = {}
    overruled: Dict[str, Dict[str, object]] = {}
    for model_id, entry in generated.items():
        previous = existing.get(model_id, {})
        combined = {k: v for k, v in entry.items() if k in tables.GENERATED_KEYS}
        for key, value in previous.items():
            if key not in tables.GENERATED_KEYS or key in HUMAN_OWNED_KEYS:
                if key in entry and entry[key] != value:
                    overruled.setdefault(model_id, {})[key] = entry[key]
                combined[key] = value
        merged[model_id] = combined
    return merged, overruled


def human_owned_losses(existing: Dict[str, dict],
                       merged: Dict[str, dict]) -> List[Tuple[str, str]]:
    """``(model_id, key)`` pairs whose curated value this run would destroy.

    **This is a tripwire on :func:`merge_preserving`, not a runtime guard.**
    As long as that function is correct this cannot fire, and it never has:
    the merge copies every key in exactly the set checked here verbatim, so
    the two agree by construction. Stating that plainly matters, because a
    check that cannot fail is easy to mistake for a check that is passing.

    It is kept because the thing it watches is the thing that broke. The old
    merge lost 22 curated notes and ``--check`` reported ordinary drift,
    since it compared the merged text against the committed file - by which
    point the loss had already been folded into both sides. This compares the
    merge *inputs* instead, so the next edit to that function that reaches
    past :data:`GENERATED_KEYS` stops the sync by name rather than shipping.
    """
    losses = []
    for model_id, previous in existing.items():
        after = merged.get(model_id)
        if after is None:  # entry withdrawn from the Hub; reported as stale
            continue
        for key, value in previous.items():
            if key in tables.GENERATED_KEYS and key not in HUMAN_OWNED_KEYS:
                continue
            if after.get(key, _MISSING) != value:
                losses.append((model_id, key))
    return losses




def _sorted_json(registry: Dict[str, dict]) -> str:
    """Stable text: entries sorted by id, keys sorted inside each entry.

    Re-running on an unchanged Hub must produce a byte-identical file, or
    ``--check`` is worthless and every sync makes a noisy diff.
    """
    ordered = {model_id: dict(sorted(registry[model_id].items()))
               for model_id in sorted(registry)}
    return json.dumps(ordered, indent=2, ensure_ascii=False,
                      sort_keys=False) + "\n"


#: Where `test_registry_invariants.py` reads the one fact not derivable from
#: the committed registry JSON: what each repo's own Hub card declares.
#: Written by this script (see `build`/`main`) so it never goes stale by
#: hand-editing - a repo missing from it would make the card-bound-coverage

def build() -> Tuple[Dict[str, dict], Dict[str, dict], List[Tuple[str, str]],
                     Dict[str, List[str]]]:
    translate: Dict[str, dict] = {}
    lid: Dict[str, dict] = {}
    skipped: List[Tuple[str, str]] = []
    card_languages: Dict[str, List[str]] = {}

    repos = hub.list_repos()
    for index, summary in enumerate(sorted(repos, key=lambda r: r["id"]), 1):
        repo_id = summary["id"]
        print(f"[{index}/{len(repos)}] {repo_id}", file=sys.stderr)
        try:
            detail = hub.repo_detail(repo_id)
        except Exception as err:
            skipped.append((repo_id, f"detail fetch failed: {err}"))
            continue
        # Every repo gets a key, even when its card declares no language list
        # at all (MADLAD's does not) - `None` there is itself the fact the
        # invariant tests need: "the card says nothing", not "not looked up
        # yet". Only a real list becomes a list of codes.
        card = detail.get("cardData") or {}
        declared = card.get("language")
        # The Hub refuses anything but a bare ISO code in `language`, so a
        # card that distinguishes scripts has to put the full tags in
        # `language_bcp47` - `akk` in one, `akk-Latn` in the other. Reading
        # only the first would make the card look like it claims less than it
        # does, and the subset test would then reject a correct entry.
        bcp47 = card.get("language_bcp47")
        codes = [str(code) for code in declared] if isinstance(declared, list) else []
        if isinstance(bcp47, list):
            codes += [str(code) for code in bcp47 if str(code) not in codes]
        card_languages[repo_id] = codes or None
        files = _files_of(detail)
        kind = card_parse.classify(files, detail.get("config"))
        if kind is None:
            continue
        try:
            readme = hub.raw_file(repo_id, "README.md") if "README.md" in files else ""
            if kind == "translate":
                entries = card_parse.translate_entries(repo_id, detail, readme)
                translate.update(entries)
            else:
                entries = lid_entries(repo_id, detail, readme)
                lid.update(entries)
            for entry in entries.values():
                entry["revision"] = detail["sha"]
        except SkipRepo as err:
            skipped.append((repo_id, str(err)))
        except Exception as err:
            skipped.append((repo_id, f"{type(err).__name__}: {err}"))
    return translate, lid, skipped, card_languages


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(
        'Regenerate ``linguonnx/model_index/*.json`` from the HuggingFace API.'))
    parser.add_argument("--check", action="store_true",
                        help="do not write; exit 1 if the committed registry "
                             "differs from what the Hub now says")
    parser.add_argument("--offline", action="store_true",
                        help="with --check: verify revisions against the "
                             "cached listing, without the Hub")
    args = parser.parse_args(argv)
    if args.offline:
        if not args.check:
            parser.error("--offline needs --check")
        return check_offline()
    if args.check:
        for kind in ("translate", "lid"):
            hub._PINS.update(_hub_revisions([json.loads(
                (tables.INDEX_DIR / f"{kind}.json").read_text(encoding="utf-8"))]))

    translate, lid, skipped, card_languages = build()
    if not translate or not lid:
        print("refusing to write an empty registry; is the Hub reachable?",
              file=sys.stderr)
        return 2
    # After the empty-registry guard, so these entries cannot hide a crawl
    # that reached nothing.
    translate.update({model_id: dict(entry)
                      for model_id, entry in RULE_BASED_MODELS.items()})
    translate = {model_id: complete_native_codes(model_id, entry)
                 for model_id, entry in translate.items()}

    drift = False
    # A skipped repo used to exist only as a line on stderr, so a model that
    # dropped out of the registry left no trace anywhere a reviewer looks:
    # `--check` diffs the committed JSON against a freshly generated one, and
    # a repo that fails extraction on every run is missing from both sides of
    # that diff every time. Committing the skip list turns "this model quietly
    # stopped being published" into a reviewable diff.
    skipped_path = tables.INDEX_DIR / "skipped.json"
    skipped_text = json.dumps(dict(sorted(skipped)), indent=2,
                              ensure_ascii=False) + "\n"
    skipped_current = skipped_path.read_text(encoding="utf-8") \
        if skipped_path.exists() else ""
    if skipped_current != skipped_text:
        drift = True
        if args.check:
            print("skipped.json: DRIFT - the set of unregisterable repos "
                  "changed", file=sys.stderr)
        else:
            skipped_path.write_text(skipped_text, encoding="utf-8")
            print(f"skipped.json: wrote {len(skipped)} entries")

    # test_registry_invariants.py's card-bound-coverage tests need this cache
    # to include every repo the registry currently cites, or they silently
    # skip exactly the entry they exist to catch (see CARD_LANGUAGES_PATH).
    # Only the repos that the registry cites: other org repos (phoonnx
    # voices, audio models) have no place in a translation test cache.
    cited = {entry["hf_repo"] for registry in (translate, lid)
             for entry in registry.values() if "hf_repo" in entry}
    card_languages = {repo: langs for repo, langs in card_languages.items()
                      if repo in cited}
    card_text = json.dumps(dict(sorted(card_languages.items())), indent=2,
                           ensure_ascii=False) + "\n"
    card_current = tables.CARD_LANGUAGES_PATH.read_text(encoding="utf-8") \
        if tables.CARD_LANGUAGES_PATH.exists() else ""
    if card_current != card_text:
        drift = True
        if args.check:
            print("hub_card_languages.json: DRIFT - the cached card "
                  "languages changed", file=sys.stderr)
        else:
            tables.CARD_LANGUAGES_PATH.write_text(card_text, encoding="utf-8")
            print(f"hub_card_languages.json: wrote {len(card_languages)} entries")

    revisions_text = json.dumps(
        dict(sorted(_hub_revisions((translate, lid)).items())), indent=2) + "\n"
    revisions_current = tables.REVISIONS_PATH.read_text(encoding="utf-8") \
        if tables.REVISIONS_PATH.exists() else ""
    if revisions_current != revisions_text:
        drift = True
        if args.check:
            print("hub_revisions.json: DRIFT - the cached listing changed",
                  file=sys.stderr)
        else:
            tables.REVISIONS_PATH.write_text(revisions_text, encoding="utf-8")
            print(f"hub_revisions.json: wrote "
                  f"{len(_hub_revisions((translate, lid)))} entries")

    for kind, generated in (("translate", translate), ("lid", lid)):
        path = tables.INDEX_DIR / f"{kind}.json"
        existing = json.loads(path.read_text(encoding="utf-8")) \
            if path.exists() else {}
        _assert_generated_keys_declared(generated)
        merged, overruled = merge_preserving(existing, generated)

        # An upstream card really can carry newer truth than the committed
        # note. Keeping the curated text is the right default - a measured
        # caveat cannot be re-derived, a description can be rewritten by hand
        # in a minute - but keeping it *silently* would freeze the entry:
        # because the merged text then equals the committed file, the
        # `text == current` comparison below sees nothing, and a card
        # rewritten to "deprecated, do not use" would leave `--check`
        # reporting "in sync". 111 entries carry a committed `notes` and only
        # 22 of those are measured caveats.
        #
        # So what the generator *wanted* is committed too. The registry keeps
        # the human's text; `overruled.json` keeps the machine's, and an
        # upstream rewrite changes that file and fails `--check` like any
        # other drift. Unlike failing on the disagreement itself - which can
        # never be cleared, since a curated note differs from the generated
        # one by definition - this gate is cleared the normal way: review the
        # diff, fold in anything real, commit.
        overruled_path = tables.INDEX_DIR / f"{kind}_overruled.json"
        overruled_text = _sorted_json(overruled) if overruled else "{}\n"
        overruled_current = overruled_path.read_text(encoding="utf-8") \
            if overruled_path.exists() else ""
        if overruled_current != overruled_text:
            drift = True
            if args.check:
                print(f"OVERRULED-DRIFT {kind}.json: the generator now wants "
                      f"a different value for a field a human owns; the "
                      f"committed text is kept, review "
                      f"{overruled_path.name} for what changed",
                      file=sys.stderr)
            else:
                overruled_path.write_text(overruled_text, encoding="utf-8")
                print(f"{kind}_overruled.json: wrote {len(overruled)} entries")
        for model_id, fields in sorted(overruled.items()):
            for key in sorted(fields):
                print(f"OVERRULED {kind}.json {model_id}: kept the committed "
                      f"{key!r} over the generator's", file=sys.stderr)

        # The class `--check` was blind to: it compared the merged text with
        # the committed file, so a clobbered `notes` read as ordinary drift.
        losses = human_owned_losses(existing, merged)
        if losses:
            print(f"{kind}.json: this run would DESTROY curated data:",
                  file=sys.stderr)
            for model_id, key in losses:
                print(f"  ! {model_id}: {key}", file=sys.stderr)
            print("  refusing to write; fix merge_preserving / "
                  "GENERATED_KEYS first", file=sys.stderr)
            return 1

        # DATA-007 inverted rather than closed: a key that is in neither list
        # - a typo (`note` for `notes`), or a field whose generator was
        # deleted - is now preserved forever and is invisible to every check
        # above, because `_assert_generated_keys_declared` only ever sees the
        # *generated* registry. Listing them is enough; failing on them would
        # contradict the whole point, which is that an undeclared curated
        # field survives without asking permission first.
        undeclared = sorted({
            (model_id, key) for model_id, entry in merged.items()
            for key in entry
            if key not in tables.GENERATED_KEYS and key not in HUMAN_OWNED_KEYS})
        for model_id, key in undeclared:
            print(f"CURATED {kind}.json {model_id}: {key!r} is in neither "
                  f"GENERATED_KEYS nor HUMAN_OWNED_KEYS; preserved as "
                  f"hand-authored", file=sys.stderr)

        text = _sorted_json(merged)
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if text == current:
            print(f"{kind}.json: up to date ({len(generated)} entries)")
            continue
        drift = True
        added = sorted(set(generated) - set(existing))
        removed = sorted(set(existing) - set(generated))
        if args.check:
            print(f"{kind}.json: DRIFT - {len(added)} new, {len(removed)} "
                  f"stale, content differs", file=sys.stderr)
            for model_id in added:
                print(f"  + {model_id}", file=sys.stderr)
            for model_id in removed:
                print(f"  - {model_id}", file=sys.stderr)
        else:
            path.write_text(text, encoding="utf-8")
            print(f"{kind}.json: wrote {len(generated)} entries "
                  f"(+{len(added)} new, -{len(removed)} stale)")

    for repo_id, reason in skipped:
        print(f"skipped {repo_id}: {reason}", file=sys.stderr)

    # A silently-skipped repo is drift too: `--check` diffs the committed
    # JSON against a freshly generated one, and a repo that fails extraction
    # on *every* run is missing from both sides of that diff every time - the
    # comparison alone can never catch it (this is exactly how 43 published
    # models went unnoticed: skip, not drift). So any skip outside the
    # documented, hand-reviewed allowlist fails `--check` on its own,
    # independent of whether the JSON text changed.
    def _stem(repo_id: str) -> str:
        name = repo_id.split("/")[-1]
        return name[:-len("-onnx")] if name.endswith("-onnx") else name

    _allowlisted = (set(_KNOWN_UNRESOLVED_GROUP_MODELS) | set(_KNOWN_ARCH_MISMATCH)
                    | set(_UNSUPPORTED_TOKENIZATION) | set(UNREDISTRIBUTABLE)
                    | set(WITHDRAWN))
    unexpected_skips = [
        (repo_id, reason) for repo_id, reason in skipped
        if _stem(repo_id) not in _allowlisted
    ]
    if args.check and unexpected_skips:
        print(f"{len(unexpected_skips)} translate/lid repo(s) on the Hub "
              f"cannot be registered and are not in the documented "
              f"allowlist:", file=sys.stderr)
        for repo_id, reason in unexpected_skips:
            print(f"  ! {repo_id}: {reason}", file=sys.stderr)
        return 1

    if args.check and drift:
        return 1
    return 0
