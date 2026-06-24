/** AG-UI event types we use. */

export type AGUIEventType =
  | 'RUN_STARTED'
  | 'RUN_FINISHED'
  | 'RUN_ERROR'
  | 'STATE_SNAPSHOT'
  | 'CUSTOM';

export interface BaseEvent {
  type: AGUIEventType;
}

export interface RunStartedEvent extends BaseEvent {
  type: 'RUN_STARTED';
  runId: string;
  threadId?: string;
}

export interface RunFinishedEvent extends BaseEvent {
  type: 'RUN_FINISHED';
  runId: string;
  threadId?: string;
}

export interface RunErrorEvent extends BaseEvent {
  type: 'RUN_ERROR';
  runId?: string;
  message: string;
}

export interface StateSnapshotEvent extends BaseEvent {
  type: 'STATE_SNAPSHOT';
  snapshot: { ui: { components: UIComponent[] }; last_event_offset?: string | null };
}

export interface CustomEvent extends BaseEvent {
  type: 'CUSTOM';
  name: string;
  value: Record<string, unknown>;
}

export type AGUIEvent =
  | RunStartedEvent
  | RunFinishedEvent
  | RunErrorEvent
  | StateSnapshotEvent
  | CustomEvent;

export interface UIComponent {
  id: string;
  surface: 'workspace';
  type: string;
  title?: string;
  status?: string;
  props: Record<string, unknown>;
  version: number;
}

export interface AppStateSnapshot {
  components: Array<Pick<UIComponent, 'id' | 'version' | 'surface'>>;
  lastEventOffset?: string | null;
}
