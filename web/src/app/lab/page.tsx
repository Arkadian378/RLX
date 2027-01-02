import type { Metadata } from 'next';
import FreeLab from '@/components/lab/FreeLab';
import { listings } from '@/lib/content';
import { preview } from '@/lib/site';

const DESCRIPTION = 'Any algorithm, any world: build your own grid in 2D or 3D and compare agents side by side.';
export const metadata: Metadata = { title: 'Lab', description: DESCRIPTION, ...preview('Lab · RLX', DESCRIPTION) };

export default async function LabPage() {
  return (
    <div className="mx-auto max-w-[1500px] px-5 py-8">
      <h1 className="font-display tracking-[-0.02em] text-3xl font-semibold text-frost md:text-4xl">Any algorithm, any world.</h1>
      <p className="mt-2 max-w-3xl text-steel">
        Pick a world or build one, choose an agent, and train it. Compare two methods on the same grid, change their parameters while they learn, then test what they learned.
      </p>
      <div className="mt-6">
        <FreeLab listings={await listings()} />
      </div>
    </div>
  );
}
