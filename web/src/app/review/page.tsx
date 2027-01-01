import type { Metadata } from 'next';
import Review from '@/components/journey/Review';
import { allQuestions } from '@/lib/content';

export const metadata: Metadata = {
  title: 'Review',
  description: 'The questions of the lessons you have done, again, after longer and longer pauses.',
};

export default async function ReviewPage() {
  return (
    <div className="mx-auto max-w-3xl px-5 py-16">
      <h1 className="font-display text-4xl font-semibold tracking-[-0.02em] text-frost md:text-5xl">Review</h1>
      <p className="mt-5 mb-10 max-w-[56ch] text-lg text-steel">
        What you answered right comes back after a day, then three, then a week, and so on. What you missed comes back at once.
      </p>
      <Review questions={await allQuestions()} />
    </div>
  );
}
