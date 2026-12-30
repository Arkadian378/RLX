/** One core of a study: receives a job, trains an agent from scratch, sends back its learning curve. */
import { runSeed, type Job } from './study';

self.onmessage = (e: MessageEvent<Job>) => self.postMessage(runSeed(e.data));
