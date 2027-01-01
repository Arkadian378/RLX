import type { MetadataRoute } from 'next';
import { SITE } from '@/lib/site';
import { LESSONS } from '@/rl/registry';

export const dynamic = 'force-static';

export default function sitemap(): MetadataRoute.Sitemap {
  return ['/', '/learn', '/lab', ...LESSONS.map((l) => `/learn/${l.id}`)].map((page) => ({ url: new URL(page, SITE.url).href }));
}
