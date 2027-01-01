export type JobType = "tts" | "music" | "asr" | "podcast-mix";

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export interface JobProgressEvent {
  job_id: string;
  status: JobStatus;
  stage?: string;
  progress?: number;
  message?: string;
}

export interface VoiceSummary {
  id: string;
  name: string;
  language?: string;
}
