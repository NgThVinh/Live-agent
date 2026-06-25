// Mock patient context used by the practitioner view for the demo.
// In a real deployment this would come from the FHIR Patient resource
// resolved via the agent session.

export interface MockPatient {
  name: string;
  mrn: string;
  dob: string;       // ISO date (YYYY-MM-DD)
  sex: 'M' | 'F' | 'X';
  age: number;
  allergies: string[];
  visitDate: string; // ISO datetime
  chiefComplaint: string;
}

export const MOCK_PATIENT: MockPatient = {
  name: 'Jane Doe',
  mrn: '00482193',
  dob: '1984-03-14',
  sex: 'F',
  age: 42,
  allergies: ['NKDA'],
  visitDate: '2026-06-25T09:11:00',
  chiefComplaint: 'Headache',
};

/** "Jane Doe · F · 42" — short chip for headers. */
export function formatPatientChip(p: MockPatient = MOCK_PATIENT): string {
  return `${p.name} · ${p.sex}${p.age}`;
}

/** "MRN 00482193 · DOB 1984-03-14" — longer detail line. */
export function formatPatientDetail(p: MockPatient = MOCK_PATIENT): string {
  return `MRN ${p.mrn} · DOB ${p.dob}`;
}