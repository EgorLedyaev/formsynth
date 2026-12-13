import { useEffect, useMemo, useState } from "react";

interface SafeSvgImageProps {
  svgMarkup: string | null | undefined;
  alt: string;
  className?: string;
}

function extractSvgMarkup(raw: string | null | undefined): string | null {
  if (!raw) {
    return null;
  }
  const trimmed = raw.trim();
  const svgStart = trimmed.search(/<svg[\s>]/i);
  if (svgStart === -1) {
    return null;
  }
  return trimmed.slice(svgStart);
}

export function isValidSvgMarkup(raw: string | null | undefined): boolean {
  return extractSvgMarkup(raw) !== null;
}

export function SafeSvgImage({ svgMarkup, alt, className }: SafeSvgImageProps) {
  const normalizedSvg = useMemo(() => extractSvgMarkup(svgMarkup), [svgMarkup]);
  const [blobUrl, setBlobUrl] = useState<string | null>(null);

  useEffect(() => {
    if (normalizedSvg === null) {
      setBlobUrl(null);
      return;
    }
    const blob = new Blob([normalizedSvg], {
      type: "image/svg+xml;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    setBlobUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [normalizedSvg]);

  if (blobUrl === null) {
    return null;
  }

  return <img src={blobUrl} alt={alt} className={className} />;
}
