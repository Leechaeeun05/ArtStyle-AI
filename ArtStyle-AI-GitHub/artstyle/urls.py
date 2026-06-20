from django.urls import path

from artstyle import views

urlpatterns = [
    path("", views.index, name="index"),
    path("api/analyze/", views.analyze, name="analyze"),
    path("api/health/", views.health, name="health"),
]
