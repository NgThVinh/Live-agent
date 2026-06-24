import type { UIComponent } from './types';

/** Client-side mirror of the server's AppState. */
export class AppState {
  components: UIComponent[] = [];

  reconcile(snapshot: { ui: { components: UIComponent[] } }): void {
    const next: UIComponent[] = [];
    const byId = new Map(this.components.map((c) => [c.id, c]));
    for (const incoming of snapshot.ui.components) {
      const existing = byId.get(incoming.id);
      if (existing && existing.version >= incoming.version) {
        next.push(existing);
      } else {
        next.push(incoming);
      }
    }
    this.components = next;
  }

  getForm(): UIComponent | undefined {
    return this.components.find((c) => c.type.startsWith('form.'));
  }

  getInsights(): UIComponent[] {
    return this.components.filter((c) => c.type === 'insight_card');
  }
}
