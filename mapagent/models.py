"""Tool inputs. The model fills these in; Pydantic rejects anything out of bounds."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Miles = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
Acres = Annotated[float, Field(ge=0, le=2_000_000, allow_inf_nan=False)]
Limit = Annotated[int, Field(ge=1, le=100)]
Counties = Annotated[list[Annotated[str, Field(min_length=1, max_length=40)]], Field(max_length=20)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SiteFilters(Strict):
    """Filters shared by every tool that returns sites. Bounds are inclusive unless named in strict_limits."""
    min_acres: Acres = Field(0, description="Smallest size, inclusive. For 'more than X', add min_acres to strict_limits.")
    max_acres: Acres | None = Field(None, description="Largest size, inclusive. For 'less than X', add max_acres to strict_limits.")
    min_power_miles: Miles | None = Field(None, description="Minimum miles to the nearest mapped transmission line, inclusive.")
    max_power_miles: Miles | None = Field(None, description="Maximum miles to the nearest mapped transmission line, inclusive.")
    min_highway_miles: Miles | None = Field(None, description="Minimum miles to the nearest highway, inclusive.")
    max_highway_miles: Miles | None = Field(None, description="Maximum miles to the nearest highway, inclusive.")
    counties: Counties = Field(default_factory=list, description="Only these counties. Names without the word County. Empty means all.")
    exclude_counties: Counties = Field(default_factory=list, description="Leave out these counties. Use for 'not in X County'.")

    strict_limits: list[Literal['min_acres','max_acres','min_power_miles','max_power_miles','min_highway_miles','max_highway_miles']] = Field(default_factory=list, max_length=6, description="Use exact > or < for these supplied thresholds. Do not change the number.")

    @model_validator(mode='after')
    def ordered_bounds(self):
        for key in self.strict_limits:
            if getattr(self, key) is None:
                raise ValueError('Strict limits require a supplied threshold')
        for field in ('acres','power_miles','highway_miles'):
            lo,hi=getattr(self,'min_'+field),getattr(self,'max_'+field)
            if lo is not None and hi is not None and (lo>hi or (lo==hi and any(k in self.strict_limits for k in ('min_'+field,'max_'+field)))):
                raise ValueError('Minimum must be below maximum for exclusive bounds, or at most maximum otherwise')
        return self


class Point(Strict):
    latitude: Annotated[float, Field(ge=-90, le=90, allow_inf_nan=False)]
    longitude: Annotated[float, Field(ge=-180, le=180, allow_inf_nan=False)]


class SearchSites(SiteFilters):
    """Filter sites by size, county and distance to infrastructure."""
    sort_by: Literal["acres", "smallest", "power", "highway"] = Field(
        "acres", description="acres sorts largest first; smallest sorts smallest first; power and highway sort nearest first.")
    limit: Limit = 20


class SitesNear(SiteFilters):
    """Find sites within a radius of a point, with the same optional filters as search_sites.

    Use geocode_place first for a place name. Results are sorted nearest first.
    """
    latitude: Annotated[float, Field(ge=-90, le=90, allow_inf_nan=False)]
    longitude: Annotated[float, Field(ge=-180, le=180, allow_inf_nan=False)]
    radius_miles: Annotated[float, Field(gt=0, le=100, allow_inf_nan=False)] = 5
    more_points: Annotated[list[Point], Field(max_length=4)] = Field(
        default_factory=list,
        description="Extra points for 'near A or near B'. A site matches when it is within the radius of any point.")
    limit: Limit = 20


class GeocodePlace(Strict):
    """Look up the coordinates of a town or other named place.

    Each result has match set to exact or close. A close match is a likely spelling
    or abbreviation of the name asked for.
    """
    name: Annotated[str, Field(min_length=1, max_length=80)]
