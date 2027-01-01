import type { Metadata, Viewport } from 'next';
import { Hubot_Sans, JetBrains_Mono, Mona_Sans } from 'next/font/google';
import 'katex/dist/katex.min.css';
import './globals.css';
import Header from '@/components/site/Header';
import Footer from '@/components/site/Footer';
import { SITE, preview } from '@/lib/site';

const sans = Mona_Sans({ variable: '--font-mona', subsets: ['latin'] });
const mono = JetBrains_Mono({ variable: '--font-jetbrains', subsets: ['latin'] });
const display = Hubot_Sans({ variable: '--font-hubot', subsets: ['latin'], axes: ['wdth'] });

export const metadata: Metadata = {
  title: { default: `${SITE.name} · ${SITE.tagline}`, template: `%s · ${SITE.name}` },
  description: SITE.description,
  authors: [{ name: SITE.author }],
  metadataBase: new URL(SITE.url),
  ...preview(`${SITE.name} · ${SITE.tagline}`, SITE.description),
};

export const viewport: Viewport = { themeColor: '#0F1219' };

export default function RootLayout({ children }: LayoutProps<'/'>) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable} ${display.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col bg-ink text-frost">
        <Header />
        <main className="flex-1">{children}</main>
        <Footer />
      </body>
    </html>
  );
}
