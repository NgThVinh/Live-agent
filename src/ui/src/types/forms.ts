// Form catalog + session mint wire types — mirrors the backend
// Pydantic models in src/schemas/forms.py and src/schemas/session.py.

export type FormFieldType =
  | 'string'
  | 'integer'
  | 'number'
  | 'boolean'
  | 'string_list';

export interface FormFieldSummary {
  name: string;
  type: FormFieldType;
  required: boolean;
  enum?: string[] | null;
  description?: string;
}

export interface FormSummary {
  type: string;
  title: string;
  description: string;
  field_count: number;
}

export interface FormDetail {
  type: string;
  title: string;
  description: string;
  fields: FormFieldSummary[];
  output_schema: Record<string, unknown>;
  // NOTE: prompt is server-side only — never present on the wire.
}

export interface FormListResponse {
  forms: FormSummary[];
}

export interface FormConflictEvent {
  type: 'form_conflict';
  field: string;
  value_user: unknown;
  value_agent: unknown;
  ts_user: number;
  ts_agent: number;
}

export interface SessionMintRequest {
  form_type?: string;
  name?: string | null;
  form_sha?: string;
}

export interface SessionMintResponse {
  session_id: string;
  created_at: string;
  form_type: string;
  name?: string | null;
  form_sha: string;
}

export interface SessionSummary {
  session_id: string;
  created_at: string;
  last_event_at?: string | null;
  form_type: string;
  status: string;
  event_count: number;
  name?: string | null;
  form_sha: string;
}
