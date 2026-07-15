"use client";

import { useState } from "react";

interface RevealProps {
  label?: string;
  children: React.ReactNode;
  defaultOpen?: boolean;
}

export function Reveal({ label = "为什么?", children, defaultOpen = false }: RevealProps) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div>
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="text-[11px] text-accent hover:text-cyan-200 underline-offset-2 hover:underline"
      >
        {open ? "▼" : "▶"} {label}
      </button>
      {open ? <div className="mt-2">{children}</div> : null}
    </div>
  );
}
