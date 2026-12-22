import "react-pdf/dist/Page/TextLayer.css";
import { type ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import { marksOnPage } from "../review";
import type { EvidenceSpan } from "../types";

// Has to be set in the module that renders the pages.
pdfjs.GlobalWorkerOptions.workerSrc = new URL(
  "pdfjs-dist/build/pdf.worker.min.mjs",
  import.meta.url,
).toString();

const OPTIONS = {
  cMapUrl: "/pdfjs/cmaps/",
  iccUrl: "/pdfjs/iccs/",
  standardFontDataUrl: "/pdfjs/standard_fonts/",
  wasmUrl: "/pdfjs/wasm/",
};
const ZOOM_STEPS = [1, 1.25, 1.5, 2, 3];

export interface Target {
  span: EvidenceSpan;
  request: number; // Counts up, so that asking for the same evidence again scrolls and pulses again
}

interface PdfViewerProps {
  url: string;
  documentId: string;
  spans: EvidenceSpan[];
  target: Target | null;
  pageHeader: (page: number) => ReactNode;
}

interface Size {
  width: number;
  height: number;
}

export function PdfViewer({ url, documentId, spans, target, pageHeader }: PdfViewerProps) {
  const frame = useRef<HTMLDivElement>(null);
  const [frameWidth, setFrameWidth] = useState(0);
  const [pages, setPages] = useState<Size[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [zoom, setZoom] = useState(0);

  useLayoutEffect(() => {
    if (!frame.current) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setFrameWidth(Math.floor(entry.contentRect.width));
    });
    observer.observe(frame.current);
    return () => observer.disconnect();
  }, []);

  // Knowing every size up front lets us scroll to a page before it has been drawn.
  async function measure(pdf: PdfDocument) {
    try {
      const numbers = Array.from({ length: pdf.numPages }, (_, index) => index + 1);
      const loaded = await Promise.all(numbers.map((number) => pdf.getPage(number)));
      setPages(
        loaded.map((page) => {
          const { width, height } = page.getViewport({ scale: 1 });
          return { width, height };
        }),
      );
    } catch {
      setFailed(true);
    }
  }

  const width = frameWidth * (ZOOM_STEPS[zoom] ?? 1);
  const problem = (
    <p role="alert" className="p-6 text-blotter-text">
      This PDF cannot be displayed. Upload it again, or open the original file.
    </p>
  );
  return (
    <div className="relative min-h-0 flex-1">
      <div className="h-full overflow-auto px-6 pb-16 motion-safe:scroll-smooth">
        <div ref={frame}>
          {failed ? (
            problem
          ) : (
            <Document
              file={url}
              options={OPTIONS}
              onLoadSuccess={(pdf) => void measure(pdf)}
              loading={<p className="p-6 text-blotter-text">Opening document…</p>}
              error={problem}
            >
              {width > 0 &&
                pages?.map((size, index) => (
                  <PageSlot
                    key={index}
                    label={`Page ${index + 1} of ${pages.length}`}
                    header={pageHeader(index + 1)}
                    number={index + 1}
                    width={width}
                    height={(width * size.height) / size.width}
                    documentId={documentId}
                    spans={spans}
                    target={target?.span.document_id === documentId ? target : null}
                  />
                ))}
            </Document>
          )}
        </div>
      </div>
      <div className="absolute right-5 bottom-4 flex gap-1 rounded bg-blotter-deep p-1 text-white">
        <ZoomButton label="Zoom out" disabled={zoom === 0} onClick={() => setZoom(zoom - 1)}>
          −
        </ZoomButton>
        <ZoomButton
          label="Zoom in"
          disabled={zoom === ZOOM_STEPS.length - 1}
          onClick={() => setZoom(zoom + 1)}
        >
          +
        </ZoomButton>
      </div>
    </div>
  );
}

interface PdfDocument {
  numPages: number;
  getPage: (number: number) => Promise<{ getViewport: (options: { scale: number }) => Size }>;
}

interface ZoomButtonProps {
  label: string;
  disabled: boolean;
  onClick: () => void;
  children: ReactNode;
}

function ZoomButton({ label, children, ...props }: ZoomButtonProps) {
  return (
    <button
      type="button"
      aria-label={label}
      className="size-8 rounded text-xl leading-none hover:bg-blotter disabled:opacity-40"
      {...props}
    >
      {children}
    </button>
  );
}

interface PageSlotProps {
  label: string;
  header: ReactNode;
  number: number;
  width: number;
  height: number;
  documentId: string;
  spans: EvidenceSpan[];
  target: Target | null;
}

function PageSlot(props: PageSlotProps) {
  const { label, header, number, width, height, documentId, spans, target } = props;
  const slot = useRef<HTMLDivElement>(null);
  const activeMark = useRef<SVGRectElement>(null);
  const [isNear, setIsNear] = useState(false);
  const request = target?.span.page === number ? target.request : null;

  // Long documents would take a lot of memory if every page were drawn at once.
  useEffect(() => {
    if (!slot.current) return;
    const observer = new IntersectionObserver(
      ([entry]) => setIsNear(entry?.isIntersecting ?? false),
      { rootMargin: "800px" },
    );
    observer.observe(slot.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (request === null) return;
    if (activeMark.current) activeMark.current.scrollIntoView({ block: "center" });
    else slot.current?.scrollIntoView({ block: "start" });
  }, [request]);

  const unplaced = spans.filter(
    (span) =>
      span.document_id === documentId &&
      span.page === number &&
      span.provenance_mode === "page_only",
  );
  return (
    <div ref={slot} role="group" aria-label={label} className="scroll-mt-2 pt-3" style={{ width }}>
      <div className="flex flex-wrap items-baseline gap-x-3 pb-2 text-sm text-blotter-text">
        <span>{label}</span>
        {header}
      </div>
      {unplaced.length > 0 && <UnplacedNotice spans={unplaced} />}
      <div
        className={`relative bg-white ${unplaced.length > 0 ? "ring-4 ring-marker" : ""}`}
        style={{ width, height }}
      >
        {isNear && (
          <Page
            pageNumber={number}
            width={width}
            renderAnnotationLayer={false}
            loading=""
            error={<p className="p-6">This page cannot be displayed.</p>}
          />
        )}
        <svg
          aria-hidden
          viewBox={`0 0 ${width} ${height}`}
          className="pointer-events-none absolute inset-0 z-10 size-full mix-blend-multiply"
        >
          {marksOnPage(spans, documentId, number).map((span, index) => {
            const active = span === target?.span;
            const [x0, y0, x1, y1] = span.bbox;
            return (
              <rect
                // A new key restarts the pulse.
                key={active ? `${index}-${request}` : index}
                ref={active ? activeMark : undefined}
                data-testid="mark"
                data-active={active}
                rx={2}
                className={`fill-marker stroke-ink ${active ? "motion-safe:animate-mark" : "opacity-60"}`}
                strokeWidth={active ? 1.5 : 0.5}
                x={x0 * width - 3}
                y={y0 * height - 2}
                width={(x1 - x0) * width + 6}
                height={(y1 - y0) * height + 4}
              />
            );
          })}
        </svg>
      </div>
    </div>
  );
}

function UnplacedNotice({ spans }: { spans: EvidenceSpan[] }) {
  return (
    <div role="note" className="mb-3 rounded bg-marker px-3 py-2 text-ink">
      <p>
        Only a vision model read this, so its exact position is unknown. Compare it with the page:
      </p>
      <ul className="flex flex-wrap gap-x-6 font-semibold">
        {spans.map((span, index) => (
          <li key={index}>{span.quote}</li>
        ))}
      </ul>
    </div>
  );
}
