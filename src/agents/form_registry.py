"""Compatibility shim for the form registry.

The YAML-driven registry lives in `src.forms_runtime.registry` and is
populated at boot from `forms/*.yaml` by `app.lifespan`. The legacy
hardcoded `FormSpec` / `FORM_REGISTRY` (pre-2026-06-25) is still used
by the worker / AGUI bus and the existing `test_form_registry.py`
suite. Both are re-exported from here so existing imports continue to
work:

  - `from src.agents.form_registry import resolve_form_spec` →
    legacy `FormSpec` (dict-backed, no YAML dependency)
  - `from src.agents.form_registry import FormSpec, FORM_REGISTRY,
    build_outpatient_exam_agent` → legacy symbols
  - `from src.agents.form_registry import get, get_catalog,
    list_specs, set_catalog` → new YAML-driven accessors

Note: `resolve_form_spec` is deliberately NOT re-exported from the
new registry here — the legacy contract (returning `FormSpec`) is
preserved. New code that wants the YAML shape should import
`from src.forms_runtime.registry import resolve_form_spec` directly.

A later task (Task 5/6: worker migration) will switch the worker +
AGUI bus to consume `FormYamlSpec` from the new catalog; at that
point the legacy module and these aliases can be removed.
"""

from src.agents._form_registry_legacy import (  # noqa: F401
    FORM_REGISTRY,
    FormSpec,
    build_outpatient_exam_agent,
    resolve_form_spec,
)
from src.forms_runtime.registry import (  # noqa: F401
    get,
    get_catalog,
    list_specs,
    set_catalog,
)
