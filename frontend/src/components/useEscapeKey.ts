import { useEffect } from "react";

let activeScrollLockCount = 0;
let savedBodyOverflow: string | null = null;

export function useBodyScrollLock(locked: boolean): void {
  useEffect(() => {
    if (!locked) {
      return;
    }
    if (activeScrollLockCount === 0) {
      savedBodyOverflow = document.body.style.overflow;
      document.body.style.overflow = "hidden";
    }
    activeScrollLockCount += 1;

    return () => {
      activeScrollLockCount = Math.max(0, activeScrollLockCount - 1);
      if (activeScrollLockCount === 0) {
        document.body.style.overflow = savedBodyOverflow ?? "";
        savedBodyOverflow = null;
      }
    };
  }, [locked]);
}

export function useEscapeKey(active: boolean, onEscape: () => void): void {
  useEffect(() => {
    if (!active) {
      return;
    }
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") {
        event.preventDefault();
        onEscape();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [active, onEscape]);
}

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    return true;
  }
  return target.isContentEditable;
}

export function useArrowListNavigation<T>(
  items: readonly T[],
  selectedKey: string | null,
  getKey: (item: T) => string,
  onSelect: (item: T) => void,
  enabled: boolean,
): void {
  useEffect(() => {
    if (!enabled || items.length === 0) {
      return;
    }
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key !== "ArrowDown" && event.key !== "ArrowUp") {
        return;
      }
      if (isEditableElement(event.target)) {
        return;
      }
      event.preventDefault();
      const currentIdx =
        selectedKey !== null
          ? items.findIndex((item) => getKey(item) === selectedKey)
          : -1;
      if (event.key === "ArrowDown") {
        const nextIdx =
          currentIdx === -1 ? 0 : Math.min(items.length - 1, currentIdx + 1);
        onSelect(items[nextIdx]);
      } else {
        const prevIdx =
          currentIdx === -1 ? items.length - 1 : Math.max(0, currentIdx - 1);
        onSelect(items[prevIdx]);
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [enabled, items, selectedKey, getKey, onSelect]);
}
