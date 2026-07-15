/**
 * Render a list of driver bullets as inline pill chips.
 * Optionally pair with a longer `text` shown above.
 */

interface RationaleChipsProps {
  text?: string;
  drivers?: string[];
  className?: string;
}

export function RationaleChips({ text, drivers, className }: RationaleChipsProps) {
  const hasText = text && text.trim().length > 0;
  const items = drivers || [];
  if (!hasText && items.length === 0) return null;

  return (
    <div className={className}>
      {hasText ? (
        <p className="text-xs text-zinc-400 leading-relaxed">{text}</p>
      ) : null}
      {items.length > 0 ? (
        <div className="mt-1.5 flex flex-wrap gap-1.5">
          {items.map((d, i) => (
            <span
              key={`${d}-${i}`}
              className="inline-flex items-center rounded border border-border bg-bg/60 px-2 py-0.5 text-[10px] text-zinc-400"
            >
              {d}
            </span>
          ))}
        </div>
      ) : null}
    </div>
  );
}
