import type { Metadata } from 'next';
import Lab from '@/components/lab/Lab';

export const metadata: Metadata = {
  title: 'Lab',
  description: 'Any algorithm, any world: build your own grid in 2D or 3D and compare agents side by side.',
};

export default function LabPage() {
  return (
    <div className="mx-auto max-w-[1500px] px-5 py-10">
      <p className="eyebrow text-violet">Lab</p>
      <h1 className="font-display tracking-[-0.02em] mt-2 text-3xl font-bold text-crimson md:text-4xl">Any algorithm, any world.</h1>
      <p className="mt-3 max-w-2xl text-mist">
        Pick a world or build one, choose an agent, and train it. Compare two methods on the same grid, change their parameters while they learn, then test what they learned.
      </p>
      <div className="mt-8">
        <Lab />
      </div>
    </div>
  );
}
