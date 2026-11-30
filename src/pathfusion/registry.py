"""Name -> implementation registries for every pluggable component.

Adding a new component means: create a module in the matching plugin package,
decorate the class or factory with ``@register(kind, name)``, and refer to
``name`` in a YAML config. Plugin packages are imported lazily the first time a
registry of that kind is queried, so no central import list has to be edited.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any, Callable, Dict, List, Optional, TypeVar

T = TypeVar("T")

# kind -> package whose submodules hold the registered implementations.
# New kinds (encoder, aggregator, fusion, ...) are added here as they appear.
PLUGIN_PACKAGES: Dict[str, str] = {
    "task": "pathfusion.tasks",
    "region": "pathfusion.features.regions",
    "encoder": "pathfusion.features.encoders",
    "adapter": "pathfusion.models.adapters",
    "aggregator": "pathfusion.models.aggregators",
    "fusion": "pathfusion.models.fusion",
    "patient_pool": "pathfusion.models.patient_pool",
    "head": "pathfusion.models.heads",
    "proposer": "pathfusion.search.proposers",
}


class RegistryError(KeyError):
    """Raised for unknown or duplicate registry entries."""


class Registry:
    """A named collection of implementations of one component kind."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: Dict[str, Any] = {}
        self._plugins_loaded = False

    def register(self, name: str, obj: Optional[T] = None) -> Callable[[T], T] | T:
        """Register ``obj`` under ``name``; usable directly or as a decorator."""

        def _add(item: T) -> T:
            if name in self._items and self._items[name] is not item:
                raise RegistryError(
                    f"{self.kind} '{name}' is already registered "
                    f"({self._items[name]!r}); names must be unique"
                )
            self._items[name] = item
            return item

        if obj is not None:
            return _add(obj)
        return _add

    def _load_plugins(self) -> None:
        if self._plugins_loaded:
            return
        self._plugins_loaded = True
        package_name = PLUGIN_PACKAGES.get(self.kind)
        if package_name is None:
            return
        package = importlib.import_module(package_name)
        for info in pkgutil.walk_packages(package.__path__, prefix=f"{package_name}."):
            importlib.import_module(info.name)

    def get(self, name: str) -> Any:
        self._load_plugins()
        try:
            return self._items[name]
        except KeyError:
            available = ", ".join(sorted(self._items)) or "<none>"
            raise RegistryError(
                f"unknown {self.kind} '{name}'; available: {available}"
            ) from None

    def build(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Look up ``name`` and call it with the given arguments."""
        return self.get(name)(*args, **kwargs)

    def names(self) -> List[str]:
        self._load_plugins()
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        self._load_plugins()
        return name in self._items

    def __repr__(self) -> str:
        return f"Registry(kind={self.kind!r}, items={sorted(self._items)})"


_REGISTRIES: Dict[str, Registry] = {}


def get_registry(kind: str) -> Registry:
    """Return the registry for ``kind``, creating it on first use."""
    if kind not in _REGISTRIES:
        _REGISTRIES[kind] = Registry(kind)
    return _REGISTRIES[kind]


def register(kind: str, name: str) -> Callable[[T], T]:
    """Decorator: ``@register("aggregator", "gated_abmil")``."""
    return get_registry(kind).register(name)  # type: ignore[return-value]
