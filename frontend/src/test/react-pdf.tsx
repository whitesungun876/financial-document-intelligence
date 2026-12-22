// Stands in for react-pdf, because jsdom cannot draw: every document has two pages of 600 x 800.
import { type ReactNode, useEffect } from "react";

export const pdfjs = { GlobalWorkerOptions: { workerSrc: "" } };

const pdf = {
  numPages: 2,
  getPage: () => Promise.resolve({ getViewport: () => ({ width: 600, height: 800 }) }),
};

interface DocumentProps {
  file: string;
  children?: ReactNode;
  onLoadSuccess: (document: typeof pdf) => void;
}

export function Document({ file, children, onLoadSuccess }: DocumentProps) {
  // eslint-disable-next-line react-hooks/exhaustive-deps -- as react-pdf: once per file
  useEffect(() => onLoadSuccess(pdf), [file]);
  return <div data-testid="pdf" data-file={file} children={children} />;
}

export function Page({ pageNumber, width }: { pageNumber: number; width: number }) {
  return <canvas data-testid={`canvas-${pageNumber}`} data-width={width} />;
}
