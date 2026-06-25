"""Compatibility shim for the form registry.

The YAML-driven registry lives in `src.forms_runtime.registry` and is
populated at boot from `forms/*.yaml` by `app.lifespan`. The legacy
hardcoded `FormSpec` / `FORM_REGISTRY` (pre-2026-06-25) is still used
by the worker / AGUI bus and the existing `test_form_registry.py`
suite. Both are re-exported from here so existing imports continue to
work:

  - `from src.agents.form_registry import resolve_legacy_form_spec,
    FormSpec, FORM_REGISTRY, build_outpatient_exam_agent` → legacy
    symbols (the legacy resolver is exported under the
    `resolve_legacy_form_spec` name so that any 2026+ code reaching
    for `resolve_form_spec` is forced to pick the new YAML-driven one
    from `src.forms_runtime.registry` — same name, different shape)
  - `from src.agents.form_registry import get, get_catalog,
    list_specs, set_catalog` → new YAML-driven accessors

Note: `resolve_form_spec` is deliberately NOT re-exported from the
new registry here. Re-exporting it under the same name would let
callers silently get the legacy `FormSpec` shape even when they're
YAML-aware. The collision is intentional: importing
`resolve_form_spec` from `src.agents.form_registry` is now a
`NameError`, which forces every caller to choose explicitly between
the legacy `resolve_legacy_form_spec` and the new
`src.forms_runtime.registry.resolve_form_spec`.

A later task (Task 5/6: worker migration) will switch the worker +
AGUI bus to consume `FormYamlSpec` from the new catalog and drop
the `resolve_legacy_form_spec` alias; at that point the legacy
module can be deleted along with its re-exports here.
"""

from src.agents._form_registry_legacy import (  # noqa: F401
    FORM_REGISTRY,
    FormSpec,
    build_outpatient_exam_agent,
    resolve_legacy_form_spec,
)
from src.forms_runtime.registry import (  # noqa: F401
    get,
    get_catalog,
    list_specs,
    set_catalog,
)
