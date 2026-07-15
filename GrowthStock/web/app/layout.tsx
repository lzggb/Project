import "./globals.css";
import { Providers } from "@/components/Providers";

export const metadata = {
  title: "GrowthStock",
  description: "Quantamental stock recommendation system",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN">
      <body className="min-h-screen bg-bg text-zinc-200">
        <Providers>
          <header className="border-b border-border px-6 py-4 flex items-center justify-between">
            <a href="/" className="text-lg font-semibold tracking-wide">
              <span className="text-accent">●</span> GrowthStock
            </a>
            <nav className="flex gap-6 text-sm">
              <a href="/" className="hover:text-accent">Runs</a>
              <a href="/backtest" className="hover:text-accent">Backtest</a>
              <a href="https://github.com" className="hover:text-accent text-zinc-500">GitHub</a>
            </nav>
          </header>
          <main className="px-6 py-6 max-w-[1400px] mx-auto">{children}</main>
        </Providers>
      </body>
    </html>
  );
}
