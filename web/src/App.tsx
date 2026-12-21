import { useEffect, useState } from "react";
import { About } from "./pages/About";
import { Admin } from "./pages/Admin";
import { Interpreter } from "./pages/Interpreter";
import { Recorder } from "./pages/Recorder";

const PAGES = { "": "Interpreter", kiosk: "Kiosk", recorder: "Recorder", admin: "Admin", about: "About" } as const;
type Page = keyof typeof PAGES;

function current(): Page {
  const h = location.hash.replace(/^#\/?/, "");
  return (h in PAGES ? h : "") as Page;
}

export function App() {
  const [page, setPage] = useState<Page>(current());
  useEffect(() => {
    const on = () => setPage(current());
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);
  if (page === "kiosk") {
    return (
      <main>
        <Interpreter kiosk />
        <button className="fixed bottom-3 right-3 rounded bg-neutral-800 px-3 py-1 text-sm"
          onClick={() => document.documentElement.requestFullscreen?.()}>Full screen</button>
      </main>
    );
  }
  return (
    <>
      <header className="flex items-center gap-4 border-b border-neutral-800 px-4 py-3">
        <span className="text-lg font-bold text-amber-400">Sign Language Interpreter</span>
        <nav aria-label="Main" className="flex gap-3 text-sm">
          {(Object.keys(PAGES) as Page[]).map((p) => (
            <a key={p} href={`#/${p}`} aria-current={p === page ? "page" : undefined}
              className={p === page ? "text-amber-300 underline" : "text-neutral-300"}>{PAGES[p]}</a>
          ))}
        </nav>
      </header>
      <main>
        {page === "" && <Interpreter />}
        {page === "recorder" && <Recorder />}
        {page === "admin" && <Admin />}
        {page === "about" && <About />}
      </main>
    </>
  );
}
